"""Concurrency and PEP 703 free-threading safety tests for ``regionmaskx``."""

from __future__ import annotations

import sys
import threading
import warnings

import numpy as np
import pytest


def test_gil_stays_disabled_on_free_threaded_python() -> None:
    """Importing ``regionmaskx`` and ``_regionmaskx_rs`` keeps the GIL disabled with no RuntimeWarning."""
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if is_gil_enabled is None or is_gil_enabled():
        pytest.skip("interpreter is running with the GIL enabled")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        import regionmaskx  # noqa: F401
        import regionmaskx._regionmaskx_rs  # noqa: F401

    assert sys._is_gil_enabled() is False


def test_concurrent_prepared_sparse_and_reduction_plan() -> None:
    """Shared ``PreparedRegions``, ``SparseMask3D``, and ``ReductionPlan`` stay deterministic across threads."""
    import regionmaskx as rmx
    from regionmaskx._regionmaskx_rs import ReductionPlan

    countries = rmx.defined_regions.natural_earth.countries_110[["China", "India", "Brazil"]]
    prep = countries._prepared

    lon = np.linspace(-179.5, 179.5, 72, dtype=np.float64)
    lat = np.linspace(-89.5, 89.5, 36, dtype=np.float64)
    rng = np.random.default_rng(42)
    data = rng.normal(size=(3, lat.size, lon.size)).astype(np.float64)

    ref_i16 = prep.mask_rectilinear_i16(lon, lat)
    ref_bool = prep.mask_rectilinear_3d_bool(lon, lat)
    ref_frac = prep.mask_rectilinear_3d_frac(lon, lat)
    sparse = prep.mask_rectilinear_3d_sparse(lon, lat, fractional=True)
    ref_sparse_dense = sparse.to_dense_frac()
    ref_sparse_mean = sparse.reduce(data, kind="mean")

    plan = ReductionPlan.from_dense_mask_i32(
        ref_i16.astype(np.int32),
        (lat.size, lon.size),
        prep.numbers,
        fill_value=-1,
        lat=lat,
        cos_lat=True,
    )
    ref_plan_mean = plan.reduce(data, kind="mean")
    ref_plan_multi = plan.reduce_multi(data, ["mean", "sum"])
    ref_rmxp = plan.to_rmxp_bytes('{"source":"free-thread-test"}')
    ref_regions_mean = countries.regional_mean(data, lon, lat, weights="cos_lat")

    errors: list[BaseException] = []
    n_threads = 8
    barrier = threading.Barrier(n_threads)

    def worker(tid: int) -> None:
        try:
            barrier.wait()
            for step in range(10):
                mode = (tid + step) % 7
                if mode == 0:
                    np.testing.assert_array_equal(prep.mask_rectilinear_i16(lon, lat), ref_i16)
                elif mode == 1:
                    np.testing.assert_array_equal(prep.mask_rectilinear_3d_bool(lon, lat), ref_bool)
                elif mode == 2:
                    np.testing.assert_allclose(
                        prep.mask_rectilinear_3d_frac(lon, lat), ref_frac, rtol=0, atol=0
                    )
                elif mode == 3:
                    np.testing.assert_allclose(sparse.to_dense_frac(), ref_sparse_dense, rtol=0, atol=0)
                    np.testing.assert_allclose(sparse.reduce(data, kind="mean"), ref_sparse_mean, rtol=1e-12)
                elif mode == 4:
                    np.testing.assert_allclose(plan.reduce(data, kind="mean"), ref_plan_mean, rtol=1e-12)
                    np.testing.assert_allclose(
                        plan.reduce_multi(data, ["mean", "sum"]), ref_plan_multi, rtol=1e-12
                    )
                elif mode == 5:
                    assert plan.to_rmxp_bytes('{"source":"free-thread-test"}') == ref_rmxp
                    assert sparse.nnz > 0 and plan.nnz > 0
                else:
                    got = countries.regional_mean(data, lon, lat, weights="cos_lat")
                    np.testing.assert_allclose(got, ref_regions_mean, rtol=1e-12)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent free-threading errors: {errors!r}"


def test_concurrent_defined_regions_cold_cache_and_providers() -> None:
    """Concurrent cold-start ``defined_regions`` and custom provider loads stay race-free."""
    import regionmaskx as rmx
    from regionmaskx import defined

    provider_name = "_test_free_thread_provider"
    load_calls = 0

    def provider_loader():
        nonlocal load_calls
        load_calls += 1
        return rmx.defined_regions.giorgi

    with defined._CACHE_LOCK:
        saved_cache = dict(defined._CACHE)
        defined._CACHE.clear()

    rmx.register_provider(provider_name, provider_loader)
    try:
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        results: list[tuple[object, object, object, object]] = []
        results_lock = threading.Lock()
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait()
                ar6 = rmx.defined_regions.ar6.all
                giorgi = rmx.defined_regions.giorgi
                srex = rmx.defined_regions.srex
                prov = getattr(rmx.defined_regions, provider_name)
                with results_lock:
                    results.append((ar6, giorgi, srex, prov))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"concurrent defined_regions errors: {errors!r}"
        assert len(results) == n_threads
        first_ar6, first_giorgi, first_srex, first_prov = results[0]
        for ar6, giorgi, srex, prov in results[1:]:
            assert ar6 is first_ar6
            assert giorgi is first_giorgi
            assert srex is first_srex
            assert prov is first_prov
        assert load_calls == 1
    finally:
        with defined._CACHE_LOCK:
            defined._CUSTOM_PROVIDERS.pop(provider_name, None)
            defined._CACHE.pop(f"provider:{provider_name}", None)
            defined._CACHE.update(saved_cache)
