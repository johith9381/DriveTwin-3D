PYTHON := .venv/bin/python

.PHONY: ingest physics backbones nested-cv holdout verify assets demo test

ingest:
	$(PYTHON) -m data_pipeline.ingest && $(PYTHON) -m data_pipeline.splitter

physics:
	$(PYTHON) -m data_pipeline.physics_extractor

backbones:
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone videomaev2 --size 224 --horizon 500
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone videomaev2 --size 336 --horizon 500
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone timesformer --size 224 --horizon 500 --saliency
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone timesformer --size 336 --horizon 500
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone vjepa2 --size 224 --horizon 500
	$(PYTHON) -m data_pipeline.backbone_extractor --backbone jpegs --size 224 --horizon 500

nested-cv:
	$(PYTHON) -u -m experiments.nested_cv

holdout:
	$(PYTHON) -u -m experiments.run_sealed_holdout

verify:
	$(PYTHON) -m scripts.verify_results

assets:
	$(PYTHON) -m scripts.prepare_demo_clips
	$(PYTHON) -m scripts.generate_paper_assets --ui-url http://127.0.0.1:8000

demo:
	cd frontend && npm run build
	$(PYTHON) -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

test:
	$(PYTHON) -m pytest -v tests/
