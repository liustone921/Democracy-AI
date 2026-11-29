"""python -m affect.train STEP [STEP ...] | all: fits the components in dependency order, each step in its own process.

A step reads what the steps before it wrote under $AFFECT_ARTIFACTS and writes its own folder there. Each step runs
in a fresh spawned process and imports its component's module inside its function, so that no process holds LightGBM
and torch together (readers/__init__.py says why). README.md gives each step's inputs, outputs and time.
"""

from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path

from affect import blend_fit, paths, ratings, readers, speeches
from affect.core import Language, languages
from affect.speeches import Split


def surface(artifacts: Path) -> None:
    """S_V, S_A: the surface statistics ridge on EmoBank and Facebook-VA (owner B)."""
    from affect.readers import surface as module

    module.train(ratings.human_training(paths.PUBLIC)).save(artifacts / "surface")


def lexicon(artifacts: Path) -> None:
    """F3_V, F3_A: French NRC v1 merged with the native French norms, negation scope reflected (owner B)."""
    from affect.readers import lexicon as module

    nrc, norms = ratings.nrc_vad(paths.PUBLIC, Language.FRENCH), ratings.french_norms(paths.PUBLIC)
    module.train(nrc, norms).save(artifacts / "lexicon_fr")


def allocine(artifacts: Path) -> None:
    """AV_V: TF-IDF and logistic regression on Allociné's French movie reviews, C chosen on its validation split."""
    from affect.readers import allocine as module

    module.train(paths.PUBLIC / "allocine").save(artifacts / "allocine")


def word2vec(artifacts: Path) -> None:
    """T3 (axes) and M (sif): skip-gram word2vec per language on fit, seed axes and the SIF ridge (owner B)."""
    from affect.readers import word2vec as module

    vectors = module.train_vectors(speeches.load_split(Split.FIT))
    module.train_axes(vectors).save(artifacts / "axes")
    rated, translations = ratings.human_training(paths.PUBLIC), ratings.nrc_translations(paths.PUBLIC)
    module.train_sif(vectors, rated, translations).save(artifacts / "sif")


def ridge(artifacts: Path) -> None:
    """T2 and T2c: the human-ratings ridges on TF-IDF, NRC statistics and the English word2vec of `sif` (owner C)."""
    from affect.readers import ridge as module
    from affect.readers.word2vec import Vectors

    embedding = Vectors.load(artifacts / module.VECTORS, Language.ENGLISH).embedding()
    nrc = module.english_lexicon(paths.PUBLIC)
    for recipe, folder in ((module.T2, "ridge_t2"), (module.T2C, "ridge_t2c")):
        module.train(module.rated(paths.PUBLIC, recipe), nrc, embedding, recipe).save(artifacts / folder)


def bridge(artifacts: Path) -> None:
    """T2n_V, T2s_A: LightGBM from the supplied measures to T2's score of English fit speeches (owner C)."""
    from affect.readers import bridge as module

    fit = speeches.load_split(Split.FIT)
    english = fit[languages(fit.source) == Language.ENGLISH].reset_index(drop=True)
    recipes = {"bridge_valence": module.VALENCE, "bridge_arousal": module.AROUSAL}
    t2 = readers.score(artifacts, english, [recipe.target for recipe in recipes.values()])
    for folder, recipe in recipes.items():
        module.train(english, t2[recipe.target].to_numpy(float), recipe).save(artifacts / folder)


def pretrain(artifacts: Path) -> None:
    """Each language's encoder on fit speeches and the rated texts, and the wide French one (owner D); resumes.

    fr_wide (legacy enc_frwide_ep) reads Corpus.WIDE, 400M tokens: the encoder NFpbag fine-tunes.
    """
    from affect.encoder import pretrain as module
    from affect.encoder.corpus import Corpus

    for language in Language:
        module.train(language, artifacts / "pretrained" / language.value)
    wide = module.Settings(corpus=Corpus.WIDE, tokens=400e6)
    module.train(Language.FRENCH, artifacts / "pretrained" / "fr_wide", wide)


def finetune(artifacts: Path) -> None:
    """NF, NN and NFpbag (recipes.SHIPPED), the French ones on the frozen pseudo labels of record (owner D)."""
    from affect.encoder import finetune as module
    from affect.encoder.recipes import SHIPPED, Recipe, pseudo_labels

    labels = pseudo_labels(artifacts)
    for folder, shipped in SHIPPED.items():
        pseudo = labels if shipped.settings.recipe == Recipe.PSEUDO else None
        module.finetune(shipped, artifacts / "pretrained" / shipped.pretrained, artifacts / folder, pseudo)


STEPS = {  # in dependency order; moments and blend write moments.json, then blends/swap_bag.json
    **{f.__name__: f for f in (surface, lexicon, allocine, word2vec, ridge, bridge, pretrain, finetune)},
    "moments": blend_fit.fit_moments,
    "blend": blend_fit.fit_blend,
}


def main() -> None:
    """Runs the named steps, or all, in dependency order, each in a spawned process; stops at the first failure."""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("steps", nargs="+", choices=[*STEPS, "all"], help="steps to run, in any order")
    args = cli.parse_args()
    wanted = set(STEPS) if "all" in args.steps else set(args.steps)
    for name, step in STEPS.items():
        if name not in wanted:
            continue
        process = get_context("spawn").Process(target=step, args=(paths.ARTIFACTS,), name=name)
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(f"step {name} failed with exit code {process.exitcode}")
        print(f"[train] {name} done", flush=True)


if __name__ == "__main__":
    main()
