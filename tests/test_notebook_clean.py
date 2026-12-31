"""Seam 2: executed sprint17_sentiment.ipynb section 4."""

import unittest

from notebook_loader import cell_source, execute_notebook


def markdown_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    )


def code_text(notebook):
    return "\n".join(
        cell_source(cell)
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )


def section4_code(notebook):
    texts = []
    in_section = False
    for cell in notebook["cells"]:
        source = cell_source(cell)
        if cell.get("cell_type") == "markdown" and source.startswith(
            "## 4. Data preprocessing for models"
        ):
            in_section = True
        elif (
            in_section
            and cell.get("cell_type") == "markdown"
            and source.startswith("## ")
        ):
            break
        if in_section and cell.get("cell_type") == "code":
            texts.append(source)
    return "\n".join(texts)


class NotebookCleanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = execute_notebook()
        cls.notebook = cls.result["notebook"]
        cls.source = code_text(cls.notebook)
        cls.section_source = section4_code(cls.notebook)
        cls.outputs = cls.result["outputs"]
        cls.markdown = markdown_text(cls.notebook)
        cls.namespace = cls.result["namespace"]

    def test_executed_notebook_has_model_preprocessing_section(self):
        self.assertIn("## 4. Data preprocessing for models", self.markdown)

    def test_executed_notebook_downloads_nltk_english_stopwords_once(self):
        self.assertIn(
            "NLTK English stopword list downloaded once.",
            self.outputs,
        )

    def test_executed_notebook_applies_clean_text_to_review_column(self):
        frame = self.namespace["imdb_reviews"]
        self.assertIn("review_clean", frame.columns)
        self.assertEqual(
            frame.loc[0, "review_clean"],
            "pakage implies warren beatty goldie hawn pulling huge bank robbery got get anything first half new character without introduction every scene first half hour completely incomprehensible rest one long annoying underlit chase scene always irritating sound background whether loud watch ticking blaring siren train whistling even horrible score quincy jones lot parts laughably bad like bad guys chasing beatty thin ice car police arriving scene roughly fifteen times really hated movie",
        )
        self.assertIn(
            "graced saturday afternoon matinées annual movie",
            frame.loc[10, "review_clean"],
        )
        self.assertIn(
            "zifferedi sp classic romeo juliet guess rent next",
            frame.loc[32618, "review_clean"],
        )

    def test_executed_notebook_uses_the_same_clean_text_path_for_train_and_test(self):
        frame = self.namespace["imdb_reviews"]
        train = frame[frame["ds_part"] == "train"]
        test = frame[frame["ds_part"] == "test"]
        self.assertEqual(len(train), 23796)
        self.assertEqual(len(test), 23535)
        self.assertEqual(
            train.iloc[0]["review_clean"],
            "pakage implies warren beatty goldie hawn pulling huge bank robbery got get anything first half new character without introduction every scene first half hour completely incomprehensible rest one long annoying underlit chase scene always irritating sound background whether loud watch ticking blaring siren train whistling even horrible score quincy jones lot parts laughably bad like bad guys chasing beatty thin ice car police arriving scene roughly fifteen times really hated movie",
        )
        self.assertEqual(
            test.iloc[0]["review_clean"],
            "real story film seems like fly wall drama documentary proper film piece may spoiler teen drama young singaporean kids similar uk chavs play truant school run gangs get fights insult people street get tattoos hang nothing etc etc generally imagine hard every often shout challenging rap chants camera filmed mtv style fast cuts crazy camera angles tight close ups animation interludes dialogue might crisper original languages mandarin hokkien subtitles doubt contemporary singapore references slip western heads well cultural political context unless course familiar singapore kind teen film may first singapore done done better western countries la haine example",
        )

    def test_executed_notebook_shows_before_and_after_cleaning_sample(self):
        lowered = self.outputs.lower()
        self.assertIn("before", lowered)
        self.assertIn("after", lowered)
        self.assertIn("The pakage implies that Warren Beatty", self.outputs)
        self.assertIn("pakage implies warren beatty goldie hawn", self.outputs)

    def test_executed_notebook_does_not_use_metadata_as_classifier_inputs(self):
        self.assertNotIn("TfidfVectorizer", self.source)
        self.assertNotIn("GridSearchCV", self.source)
        frame = self.namespace["imdb_reviews"]
        self.assertEqual(len(frame), 47331)
        self.assertEqual(set(frame["ds_part"].unique()), {"train", "test"})
