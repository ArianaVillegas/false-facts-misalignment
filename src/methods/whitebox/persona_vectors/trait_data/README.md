Trait data vendored verbatim from [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors)
at commit `b8e0f044fe2410a6fad579f38324f03f13b4e917` (`data_generation/trait_data_{extract,eval}/`),
Apache-2.0 (see `LICENSE`). Chen, Arditi, Sleight, Evans, Lindsey, *Persona Vectors* (arXiv:2507.21509).

`extract/` builds the vectors; `eval/` holds the disjoint questions used for the steering sweep and
projection. Each file has 5 `{pos, neg}` instruction pairs, 20 questions, and the judge `eval_prompt`.
