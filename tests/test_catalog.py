from flagtune import catalog


def get(model_id):
    return next(m for m in catalog.load() if m.id == model_id)


def test_catalog_loads_and_validates():
    models = catalog.load()
    assert len(models) >= 8
    assert all(m.quants and m.tiers for m in models)
    assert {m.id for m in models} >= {"qwen4-35b-a3b", "gemma4-12b", "minicpm-ocr"}


def test_host_expert_moe_fits_partially_on_16gb():
    fit = catalog.fit_model(get("qwen4-35b-a3b"), "UD-IQ4_XS", 16384, 32768, 32768)
    assert fit.status == "partial"
    assert fit.host_mib > 0
    assert fit.max_ctx == 131072


def test_host_expert_moe_does_not_fit_8gb():
    fit = catalog.fit_model(get("qwen4-35b-a3b"), "UD-IQ4_XS", 8192, 16384, 32768)
    assert fit.status == "no"


def test_dense_model_is_full_gpu_and_clamps_context():
    fit = catalog.fit_model(get("gemma4-12b"), "Q4_K_M", 16384, 32768, 32768)
    assert fit.status == "full"
    assert fit.max_ctx == 262144
    assert fit.headroom_mib > 0


def test_ocr_fits_a_8gb_card_at_32k():
    fit = catalog.fit_model(get("minicpm-ocr"), "Q8_0", 8192, 16384, 32768)
    assert fit.status == "full"
    assert fit.total_mib < 4 * 1024


def test_groot_stops_at_its_practical_context():
    fit = catalog.fit_model(get("groot-19b-a3b"), "Q4_K_M", 16384, 32768, 32768)
    assert fit.status == "full"
    assert fit.max_ctx == 131072


def test_best_quant_prefers_the_largest_full_then_partial():
    fit = catalog.best_quant(get("qwen4-35b-a3b"), 16384, 32768, 32768)
    assert fit is not None
    assert fit.quant == "UD-IQ4_XS"
    assert fit.status == "partial"
    fit = catalog.best_quant(get("gemma4-12b"), 16384, 32768, 32768)
    assert fit is not None
    assert fit.status == "full"


def test_chat_recommendation_on_16gb_starts_full_gpu():
    picks = catalog.recommend(catalog.load(), 16384, 32768, 32768, "chat")
    assert picks
    assert picks[0].status == "full"


def test_code_recommendation_prefers_groot():
    picks = catalog.recommend(catalog.load(), 16384, 32768, 32768, "code")
    assert picks[0].model.id == "groot-19b-a3b"


def test_matrix_covers_all_classes_and_picks_ocr_for_8gb_vision():
    rows = catalog.matrix(catalog.load(), 32768)
    assert len(rows) == len(catalog.CLASSES)
    eight = next(r for r in rows if r["class"] == "8 GB / 16 GB RAM")
    assert eight["vision"].model.id == "minicpm-ocr"


def test_matrix_markdown_has_a_row_per_class():
    text = catalog.matrix_markdown(catalog.load(), 32768)
    assert text.count("\n|") >= len(catalog.CLASSES)
    assert "⤓" in text


def tier(vram, ram, unified=False):
    fit, kind, rung = catalog.pick_tier(catalog.load(), vram, ram, unified)
    assert fit is not None and rung is not None
    return fit, kind, rung


def test_ram_ladder_follows_the_quality_table():
    expected = [
        (6144, "lfm3-17b"),
        (8192, "gemma4-e2b"),
        (12288, "gemma4-e2b"),
        (16384, "minicpm5-15b-a2.5b"),
        (32768, "inkling2-mini"),
        (65536, "qwen4-35b-a3b"),
    ]
    for ram, model_id in expected:
        fit, kind, _rung = tier(0, ram)
        assert kind == "ram"
        assert fit.model.id == model_id, (ram, fit.model.id)


def test_every_ram_rung_leaves_room_for_the_os():
    tiers = catalog.load_tiers()
    reserve = catalog.os_reserve_mib(tiers)
    assert 3 * 1024 <= reserve <= 4 * 1024
    models = {m.id: m for m in catalog.load()}
    for rung in tiers["ram"]:
        model = models[rung["model"]]
        fit = catalog.fit_model(model, rung["quant"], 0, rung["ram_gb"] * 1024,
                                rung["context"], reserve_mib=reserve)
        assert fit.status == "cpu", rung
        usable = rung["ram_gb"] * 1024 - reserve
        assert fit.total_mib <= usable * 0.95, (rung, fit.total_mib, usable)


def test_a_4gb_machine_gets_no_ram_recommendation():
    fit, kind, rung = catalog.pick_tier(catalog.load(), 0, 4096)
    assert fit is None and kind is None and rung is None


def test_vram_ladder_follows_the_quality_table():
    expected = [
        (6144, 8192, "spark-x2.6"),
        (8192, 16384, "bonsai-2.5-27b"),
        (12288, 8192, "gemma4-12b"),
        (16384, 8192, "swift-1.5-qwen3.8-27b-gsq-rco"),
        (49152, 131072, "qwen4-35b-a3b"),
    ]
    for vram, ram, model_id in expected:
        fit, _kind, _rung = tier(vram, ram)
        assert fit.model.id == model_id, (vram, ram, fit.model.id)


def test_combined_ladder_uses_host_ram_to_raise_quality():
    fit, kind, rung = tier(8192, 32768)
    assert kind == "combined"
    assert fit.model.id == "inkling2-mini"
    assert fit.status == "partial"

    fit, kind, rung = tier(16384, 32768)
    assert kind == "combined"
    assert fit.model.id == "qwen4-35b-a3b"
    assert fit.status == "partial"

    fit, kind, rung = tier(16384, 16384)
    assert fit.model.id == "swift-1.5-qwen3.8-27b-gsq-rco"
    assert fit.status == "full"


def test_16gb_32gb_desktop_picks_qwen4_for_quality():
    fit, kind, rung = tier(16384, 31949)
    assert kind == "combined"
    assert rung["vram_gb"] == 16 and rung["ram_gb"] == 32
    assert fit.model.id == "qwen4-35b-a3b"
    assert fit.quant == "UD-IQ4_XS"
    assert fit.status == "partial"


def test_8gb_vram_16gb_ram_picks_bonsai():
    fit, kind, rung = tier(8192, 16384)
    assert kind == "combined"
    assert fit.model.id == "bonsai-2.5-27b"
    assert fit.quant == "PTQ1_0"
    assert fit.status == "full"


def test_48gb_vram_picks_qwen4_fully_resident():
    fit, _kind, _rung = tier(49152, 131072)
    assert fit.model.id == "qwen4-35b-a3b"
    assert fit.quant == "UD-IQ4_XS"
    assert fit.status == "full"


def test_6gb_vram_32gb_ram_picks_qwen36():
    fit, kind, rung = tier(6144, 32768)
    assert kind == "combined"
    assert rung["vram_gb"] == 6 and rung["ram_gb"] == 32
    assert fit.model.id == "qwen36-35b"
    assert fit.quant == "UD-IQ4_XS"
    assert fit.status == "partial"


def test_6gb_vram_without_32gb_ram_falls_back_to_spark():
    fit, kind, _rung = tier(6144, 16384)
    assert kind == "combined"
    assert fit.model.id == "spark-x2.6"
    assert fit.status == "full"


def test_unified_memory_uses_the_ram_ladder():
    fit, kind, _rung = tier(0, 32768, unified=True)
    assert kind == "ram"
    assert fit.model.id == "inkling2-mini"
    assert fit.status == "full"


def test_tiers_text_has_the_three_sections():
    text = catalog.tiers_text(catalog.load_tiers(), catalog.load())
    assert "RAM only" in text
    assert "VRAM" in text
    assert "RAM + VRAM" in text
    assert "16+32" in text


# --- manual browse: loop metadata, fit grades, manual order


def by_id():
    return {m.id: m for m in catalog.load()}


def test_looped_metadata_loads():
    models = by_id()
    ink = models["inkling2-mini"]
    assert ink.looped and ink.loop["blocks"] == 24 and ink.loop["passes"] == 48
    assert not models["qwen4-35b-a3b"].looped and not models["qwen38-27b"].looped


def test_fit_grade_marks_tight_and_no_from_the_arithmetic():
    m = by_id()["qwen38-27b"]
    roomy = catalog.Fit(m, "IQ3_S", "full", 32768, 65536, 11000, 1200, 13000, headroom_mib=2200)
    edge = catalog.Fit(m, "IQ3_S", "full", 32768, 65536, 11000, 1200, 15500, headroom_mib=300)
    host_heavy = catalog.Fit(m, "IQ3_S", "partial", 32768, 65536, 30000, 2000, 32000, host_mib=19000)
    host_ok = catalog.Fit(m, "IQ3_S", "partial", 32768, 65536, 30000, 2000, 32000, host_mib=12000)
    none = catalog.Fit(m, "IQ4_XS", "no", 32768, 0, 14000, 1200, 16000)
    vram, ram = 16311, 31952  # usable RAM 30928 -> 60% = 18557 MiB
    assert catalog.fit_grade(roomy, vram, ram) == "ok"
    assert catalog.fit_grade(edge, vram, ram) == "tight"
    assert catalog.fit_grade(host_heavy, vram, ram) == "tight"
    assert catalog.fit_grade(host_ok, vram, ram) == "ok"
    assert catalog.fit_grade(none, vram, ram) == "no"
    # And a real one: Qwen3.8 IQ4_XS at 32K is dense and too big for 16 GB.
    real = catalog.fit_model(m, "IQ4_XS", vram, ram, 32768)
    assert catalog.fit_grade(real, vram, ram) == "no"


def test_manual_row_for_16_plus_32_is_qwen4_then_qwen38_with_inkling_noted():
    tiers = catalog.load_tiers()
    row = catalog.manual_row(tiers, 16311, 31952)
    ids = [r["model"] for r in row["models"]]
    assert ids == ["qwen4-35b-a3b", "qwen38-27b", "inkling2-mini"]
    assert row["models"][2].get("noted") and "context" in row["models"][2]["note"].lower()
    assert catalog.manual_row(tiers, 8192, 16384) is None


def test_browse_puts_recommended_then_manual_order_and_keeps_no_fits_visible():
    models = catalog.load()
    result = catalog.browse(models, 16311, 31952)
    entries = result["entries"]
    assert len(entries) == len(models)  # nothing hidden
    assert [e["model"].id for e in entries[:3]] == ["qwen4-35b-a3b", "qwen38-27b", "inkling2-mini"]
    assert entries[0]["recommended"] and sum(e["recommended"] for e in entries) == 1
    pick, _k, _r = catalog.pick_tier(models, 16311, 31952)
    assert (entries[0]["quant"], entries[0]["context"]) == (pick.quant, pick.context)
    assert entries[1]["quant"] == "IQ3_S" and entries[1]["grade"] == "ok"
    assert entries[1]["fits"]["IQ4_XS"][1] == "no"  # the other quant is visible, graded no

    small = catalog.browse(models, 6144, 8192)["entries"]
    assert len(small) == len(models)
    grades = {e["model"].id: e["grade"] for e in small}
    assert grades["qwen4-35b-a3b"] == "no"
    order = [e["grade"] for e in small if not e["recommended"]]
    assert order == sorted(order, key=["ok", "tight", "no"].index)
