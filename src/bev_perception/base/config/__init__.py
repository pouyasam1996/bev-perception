"""Settings: what each part of the system is told to do. The values are in yamls/; the
dataclasses here say which values exist and check them. Section name = YAML file name =
module name:

  yamls/main.yaml             data       run.py       RunConfig (every section), DataConfig
  yamls/pipeline.yaml         pipeline   pipeline.py  PipelineConfig
  yamls/detector.yaml         detector   detector.py  DetectorConfig (+ architecture, image, decode)
  yamls/datasets/<name>.yaml  dataset    dataset.py   DatasetConfig (facts, never tuned)

  loader.py   YAML files + --set overrides -> one checked RunConfig

Imports nothing else from the project (like schema/).
"""
