# Downstream test fixtures

Tiny, deterministic inputs for the six `otuformer downstream classify` leaves.
No Lucaninae-v2 image, split or checkpoint file is copied here.

The fixtures are generated at test time by `tests/downstream_fixtures.py` into a
`tmp_path` directory rather than committed as binaries, so the repository keeps
no image payloads and the pixel content stays inspectable in the helper:

- flat and nested image roots with three species (`alpha`, `beta`, `gamma`)
- selection CSVs for `train` / `val` / known `test` / query / gallery roles
- feature tables in `id,dim_*` and `id,sample,dim_*` form
- a tiny `vit_tiny_patch16_224` checkpoint (`img_size=32`) for checkpoint mode

Call `write_downstream_fixture(root)` to materialise the whole set.