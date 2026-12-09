# Intent-Preserving, Unanswerable-Aware Constrained Decoding for Text-to-SPARQL

Clean-room Apache-2.0 / MIT implementation built on `Flan-T5`, combining **3-Tier Soft-Escape Constrained Decoding** with **Query-Level Differential Reverse Surprisal** to retain ABox-constrained answerable performance while detecting KG incompleteness (`NA`) and out-of-vocabulary concepts (`NK`) without silent intent drift.

## Data
- LC-QuAD 1.0 splits and predicate whitelist: `lcquad_data/`
- Local DBpedia 2016-04 dumps, Apache Jena / Fuseki, and TDB2 store (gitignored): `dbpedia_endpoint/`
