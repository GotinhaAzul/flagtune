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
    assert picks[0].model.id in {"gemma4-12b", "nemotron3.5-bolt-e4b"}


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


def test_pick_16gb_is_gemma_q4():
    fit = catalog.pick_model(catalog.load(), 16384, 32768, 32768)
    assert fit is not None
    assert fit.model.id == "gemma4-12b"
    assert fit.quant == "Q4_K_M"
    assert fit.status == "full"


def test_pick_8gb_is_the_small_vision_model():
    fit = catalog.pick_model(catalog.load(), 8192, 16384, 32768)
    assert fit is not None
    assert fit.model.id == "nemotron3.5-bolt-e4b"
    assert fit.status == "full"


def test_pick_48gb_is_the_large_moe():
    fit = catalog.pick_model(catalog.load(), 49152, 131072, 32768)
    assert fit is not None
    assert fit.model.id == "qwen4-35b-a3b"
    assert fit.quant == "UD-IQ4_XS"
    assert fit.status == "full"


def test_pick_apple_32gb_drops_to_the_smaller_quant():
    fit = catalog.pick_model(catalog.load(), 0, 32768, 32768, unified=True)
    assert fit is not None
    assert fit.model.id == "qwen4-35b-a3b"
    assert fit.quant == "UD-IQ3_XXS"
    assert fit.status == "full"


def test_pick_cpu_prefers_the_smallest_s_tier():
    fit = catalog.pick_model(catalog.load(), 0, 32768, 32768)
    assert fit is not None
    assert fit.model.id == "nemotron3.5-bolt-e4b"
    assert fit.status == "cpu"
