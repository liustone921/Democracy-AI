"""The public datasets the package reads: where each file lives under AFFECT_PUBLIC, its source, licence and citation.

A file with a `url` is a direct download; one with an `archive` comes out of another file of its set; one with neither
is made by hand, as its set's `steps` say. Every SHA-256 is the copy the shipped model was trained on.
`python -m affect.datasets` fetches what is missing (__main__.py). The files never enter the repository: their
licences stay with their owners.
"""

from __future__ import annotations

from dataclasses import dataclass

from affect.datasets import hansard


@dataclass(frozen=True)
class File:
    """One file under its set's folder: `url` downloads it, or `archive` (a file of the same set) holds it."""

    path: str  # relative to the set's folder, as ratings.py and the readers open it; an archive member keeps its path
    sha256: str
    url: str | None = None
    archive: str | None = None


@dataclass(frozen=True)
class Dataset:
    """One public set: its folder under AFFECT_PUBLIC ("" for its root), source page, licence, citation, files."""

    name: str
    folder: str
    source: str
    licence: str  # as the source states it
    citation: str
    files: tuple[File, ...]
    steps: str = ""  # how to make the files that have neither a url nor an archive

    @property
    def direct(self) -> bool:
        """Whether every file comes from a plain download, with no form, registration or hand-made step."""
        return all(f.url or f.archive for f in self.files)


GITHUB = "https://raw.githubusercontent.com"
HUGGING_FACE = "https://huggingface.co/datasets"
SPRINGER = "https://static-content.springer.com/esm"
ELSEVIER = "https://ars.els-cdn.com/content/image"
NRC = "https://saifmohammad.com/WebDocs/Lexicons"
NRC_LICENCE = (
    "NRC terms of use: free for non-commercial research and educational purposes; no redistribution; commercial use "
    "by agreement with the author (https://saifmohammad.com/WebPages/nrc-vad.html)"
)
SUPPLEMENT = "No licence stated; the journal's supplementary material"
HANSARD_STEPS = (
    "cochrane_fr_aligned.csv is the team's alignment of each English speaker's snippet to the official French "
    "Hansard (the Hansard XML set below). Its scripts live outside this repository: ask the team for the file and "
    "put it in {folder}."
)

CATALOGUE = (
    Dataset(
        "EmoBank",
        "",
        "https://github.com/JULIELab/EmoBank",
        "CC BY-SA 4.0",
        "Buechel, S. and Hahn, U. (2017). EmoBank: Studying the Impact of Annotation Perspective and Representation "
        "Format on Dimensional Emotion Analysis. EACL 2017, 578-585.",
        (
            File(
                "emobank.csv",
                "1ade4a4a453e880c0f39d0536d2b355e8a716e0cf88236c64cdb4d438cf9605b",
                f"{GITHUB}/JULIELab/EmoBank/248ce2a43e165a66d31aeaed83cff9641d6654e0/corpus/emobank.csv",
            ),
        ),
    ),
    Dataset(
        "Facebook-VA",
        "",
        "https://github.com/wwbp/additional_data_sets/tree/master/valence_arousal",
        "GNU General Public License v3 (GPLv3)",
        "Preoţiuc-Pietro, D., Schwartz, H. A., Park, G., Eichstaedt, J., Kern, M., Ungar, L. and Shulman, E. (2016). "
        "Modelling Valence and Arousal in Facebook Posts. WASSA 2016, 9-15.",
        (
            File(
                "fb_va.csv",
                "303898828e8bace5d132783275bbead1b846c293c1d6b09f07d6f1674ebda47c",
                f"{GITHUB}/wwbp/additional_data_sets/2f51266add949268cd321a2d0568fd9f39da810c/valence_arousal/"
                "dataset-fb-valence-arousal-anon.csv",
            ),
        ),
    ),
    Dataset(
        "Cochrane et al. 2022",
        "cochrane",
        "https://github.com/ccochrane/emotionTranscripts",
        "No licence stated in the repository",
        "Cochrane, C., Rheault, L., Godbout, J.-F., Whyte, T., Wong, M. W.-C. and Borwein, S. (2022). The Automatic "
        "Analysis of Emotion in Political Speech Based on Transcripts. Political Communication 39(1), 98-121. "
        "https://doi.org/10.1080/10584609.2021.1952497",
        (
            File(
                "hansardExtractedVideoTranscripts.csv",
                "72a7b6ba3142584838f64d9a575b8ea727d68fa0e71e315c6d8af6c57c24067e",
                f"{GITHUB}/ccochrane/emotionTranscripts/a96fd03134c57e947eba79e19e3ea3804281f091/"
                "hansardExtractedVideoTranscripts.csv",
            ),
            File(
                "fullCodingData.csv",
                "b6d07e2d7c216b67456b21f8595f2baf01be51e33cc4332f95029eac8245fdca",
                f"{GITHUB}/ccochrane/emotionTranscripts/a96fd03134c57e947eba79e19e3ea3804281f091/fullCodingData.csv",
            ),
            File("cochrane_fr_aligned.csv", "9fee3d042dab31c0388b82c0d63a17f134445031af9c8f8b9edbffcdbd37bab0"),
        ),
        HANSARD_STEPS,
    ),
    Dataset(
        "Hansard XML of the Canadian House of Commons",
        "cochrane/hansard_xml",
        "https://www.ourcommons.ca/en/important-notices",
        "Reproduction of the proceedings of the House of Commons permitted, accurately and not presented as official; "
        "not for commercial purpose or financial gain",
        "House of Commons of Canada, Debates (Hansard), 41st and 42nd Parliaments, the 102 sittings Cochrane et al. "
        "(2022) date to.",
        tuple(File(f"{name}.XML", sha256, hansard.url(name)) for name, sha256 in hansard.SHA256.items()),
    ),
    Dataset(
        "ParlaSent EN",
        "parlasent",
        "http://hdl.handle.net/11356/1868",
        "CC BY-SA 4.0",
        "Mochtak, M., Rupnik, P. and Ljubešić, N. (2024). The ParlaSent Multilingual Training Dataset for Sentiment "
        "Identification in Parliamentary Proceedings. LREC-COLING 2024. arXiv:2309.09783",
        tuple(
            File(
                name,
                sha256,
                f"{HUGGING_FACE}/classla/ParlaSent/resolve/0587c2b6499fbc68a7623439c2af2b24748968dc/{name}",
            )
            for name, sha256 in (
                ("ParlaSent_EN.jsonl", "77285ca68109875d4e6b9876ec32aef4bafb745d6c5c4d500d5cbb6ee55eb3e3"),
                ("ParlaSent_EN_test.jsonl", "b3c05ee1fa9d4946c8e38dc4c0967e32f6c766125525b56158b5916e56d942ce"),
            )
        ),
    ),
    Dataset(
        "IDEST",
        "idest",
        "https://osf.io/9tga3/",
        "No licence stated on the OSF project; the article is CC BY 4.0 (PLOS ONE)",
        "Kaakinen, J. K., Werlen, E., Kammerer, Y., Acartürk, C., Aparicio, X., Baccino, T., Ballenghein, U., Bergamin, "
        "P., Castells, N., Costa, A., Falé, I., Mégalakaki, O. and Ruiz-Fernández, S. (2022). IDEST: International "
        "Database of Emotional Short Texts. PLOS ONE 17(10), e0274480.",
        (
            File(
                "IDEST_Database.csv",
                "91e3e05a9495833cafe6fcb59a445b3f248c7c2a3881549e9d8741a7f94bc0b7",
                "https://osf.io/download/xh4kv/",
            ),
        ),
    ),
    Dataset(
        "NRC VAD Lexicon v2.1 (English)",
        "nrc",
        "https://saifmohammad.com/WebPages/nrc-vad.html",
        NRC_LICENCE,
        "Mohammad, S. M. (2025). NRC VAD Lexicon v2: Norms for Valence, Arousal, and Dominance for over 55k English "
        "Terms. arXiv:2503.23547",
        (
            File(
                "v21.zip",
                "8bcd04831ffda149f683f8d3091c76a3aee138ee3aa1924b67b50b9416d37df0",
                f"{NRC}/NRC-VAD-Lexicon-v2.1.zip",
            ),
            File(
                "NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt",
                "71518ac0e3cea299b43714190b4fc3ec55acf4302eb04b9c36d148aaffbe9d81",
                archive="v21.zip",
            ),
        ),
    ),
    Dataset(
        "NRC VAD Lexicon v1 (French translations)",
        "nrc",
        "https://saifmohammad.com/WebPages/nrc-vad.html",
        NRC_LICENCE,
        "Mohammad, S. M. (2018). Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English "
        "Words. ACL 2018, 174-184.",
        (
            File(
                "v1.zip",
                "f956a7814823d22b34e67af451a33095f57635f11dae98728dee891a30a83aea",
                f"{NRC}/NRC-VAD-Lexicon.zip",
            ),
            File(
                "NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt",
                "96aaa52c03f6430c68a9f18175c08d67714ab3a253b32ce36f6f85c5c3786b0e",
                archive="v1.zip",
            ),
        ),
    ),
    Dataset(
        "EMONORM",
        "emonorm",
        "https://doi.org/10.3758/s13428-012-0208-y",
        SUPPLEMENT,
        "Leveau, N., Jhean-Larose, S., Denhière, G. and Nguyen, B.-L. (2012). Validating an interlingual metanorm for "
        "emotional analysis of texts. Behavior Research Methods 44(4), 1007-1014.",
        (
            File(
                "emonorm_MOESM2.pdf",
                "2481d7e21b2427a96d72352dcf6a528b2e0ef565beb1c7daae872e97583b6229",
                f"{SPRINGER}/art%3A10.3758%2Fs13428-012-0208-y/MediaObjects/13428_2012_208_MOESM2_ESM.pdf",
            ),
            File("emonorm_fr_parsed.csv", "8c77c006bd3696b0e15fff57ed8091e0b3cd047db236b977050f41fa4fb976c2"),
        ),
        "emonorm_fr_parsed.csv is the team's parse of the metanorm table in emonorm_MOESM2.pdf, with the columns word, "
        "valence (-1 to 1), arousal (0 to 1), n_norms_valence and n_norms_arousal. No parser is in this repository: "
        "ask the team for the file and put it in {folder}.",
    ),
    Dataset(
        "FAN",
        "fan",
        "https://doi.org/10.3758/s13428-013-0431-1",
        SUPPLEMENT,
        "Monnier, C. and Syssau, A. (2014). Affective norms for French words (FAN). Behavior Research Methods 46(4), "
        "1128-1137.",
        (
            File(
                "fan_MOESM2.xlsx",
                "a57a41e27ad9d65151bd2603425f4668bada9d9d697aba88417a002e10734d15",
                f"{SPRINGER}/art%3A10.3758%2Fs13428-013-0431-1/MediaObjects/13428_2013_431_MOESM2_ESM.xlsx",
            ),
        ),
    ),
    Dataset(
        "EMA",
        "ema",
        "https://doi.org/10.1016/j.erap.2016.12.001",
        SUPPLEMENT,
        "Gobin, P., Camblats, A.-M., Faurous, W. and Mathey, S. (2017). Une base de l'émotionalité (valence, arousal, "
        "catégories) de 1286 mots français selon l'âge (EMA). European Review of Applied Psychology 67(1), 25-42.",
        (
            File(
                "ema_mmc1.xlsx",
                "c2fc641843e6c3c533594d1901e67b83cbf5fbf1d91ca6bc64854386a6edd952",
                f"{ELSEVIER}/1-s2.0-S1162908816300937-mmc1.xlsx",
            ),
        ),
    ),
    Dataset(
        "FEEL",
        "feel",
        "https://doi.org/10.1016/j.erap.2012.03.003",
        SUPPLEMENT,
        "Gilet, A.-L., Grühn, D., Studer, J. and Labouvie-Vief, G. (2012). Valence, arousal, and imagery ratings for 835 "
        "French attributes by young, middle-aged, and older adults: The French Emotional Evaluation List (FEEL). "
        "European Review of Applied Psychology 62(3), 173-181.",
        (
            File(
                "feel_mmc4.xls",
                "007bd78a39de81d57c95395811f3fea5ab3f374a8759fcd350b5235db5904ae4",
                f"{ELSEVIER}/1-s2.0-S1162908812000278-mmc4.xls",
            ),
            File("feel_sheet.csv", "4280a8cba294cc26a3366a7a6f8a4636f42028e35d2f97325261eb14cb628b4c"),
        ),
        "feel_sheet.csv is the team's CSV export of feel_mmc4.xls's FEEL sheet, with its columns renamed (word, "
        "word_en, val_g, aro_g among them). Ask the team for the file and put it in {folder}.",
    ),
    Dataset(
        "French tweets (SemEval 2017 task 4, cardiffnlp)",
        "tweet_fr",
        "https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual",
        "Creative Commons Attribution 3.0 Unported, and Twitter's Terms of Service and API Terms of Service",
        "Barbieri, F., Espinosa Anke, L. and Camacho-Collados, J. (2022). XLM-T: Multilingual Language Models in "
        "Twitter for Sentiment Analysis and Beyond. LREC 2022, 258-266.",
        tuple(
            File(
                f"{split}.parquet",
                sha256,
                f"{HUGGING_FACE}/cardiffnlp/tweet_sentiment_multilingual/resolve/"
                f"a98a0fa620246101f2217cfb3cdde65a36771618/french/{split}/0000.parquet",
            )
            for split, sha256 in (
                ("train", "b08bfce9edaedb9eacd4469bbae41caabdd17cf3e10f03171389ae47776a8057"),
                ("validation", "69e5c710a80ae2b4a1d3ef3f5917e411c2ae170e492e0bf7392c326cffdcd689"),
            )
        ),
    ),
    Dataset(
        "Allociné",
        "allocine",
        "https://huggingface.co/datasets/tblard/allocine",
        "MIT License",
        "Blard, T. (2020). French sentiment analysis with BERT. "
        "https://github.com/TheophileBlard/french-sentiment-analysis-with-bert",
        tuple(
            File(
                f"{split}.parquet",
                sha256,
                f"{HUGGING_FACE}/tblard/allocine/resolve/a4654f4896408912913a62ace89614879a549287/allocine/"
                f"{split}-00000-of-00001.parquet",
            )
            for split, sha256 in (
                ("train", "5cdabde7b62d2d56a2bc24e790cb9697057645103b607c281d82092bc5d53307"),
                ("validation", "c2a25489c7f923475a11756071acc20df1a967b58042ca853698800164e731aa"),
                ("test", "0e313c31e2db65eae40072f525eb0bc3567817baad70a85f798836b1e5be5a88"),
            )
        ),
    ),
    Dataset(
        "Europarl v7 fr-en",
        "europarl",
        "https://www.statmt.org/europarl/",
        "We are not aware of any copyright restrictions of the material. (the corpus page)",
        "Koehn, P. (2005). Europarl: A Parallel Corpus for Statistical Machine Translation. MT Summit X, 79-86.",
        (
            File(
                "fr-en.tgz",
                "80f5d52113e23bfe51f890569ed69d2a1348127bca0894d07d1d23e0d0fac1e9",
                "https://www.statmt.org/europarl/v7/fr-en.tgz",
            ),
            File(
                "europarl-v7.fr-en.en",
                "89fb4a28d1a7b97c8a77a8f94691db3d09abbfe131ce8f9e98398a4b943bacb2",
                archive="fr-en.tgz",
            ),
            File(
                "europarl-v7.fr-en.fr",
                "dfc2a6e92df0922241a12f2e33c4d1c74689958db85985a2914b34e774eee653",
                archive="fr-en.tgz",
            ),
        ),
    ),
)
