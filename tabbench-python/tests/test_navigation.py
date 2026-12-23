"""Both launchers serve the same bilingual workspace."""
import tempfile
import unittest
from html.parser import HTMLParser

from tabcompass.web import create_app


class Workspace(HTMLParser):
    def __init__(self):
        super().__init__()
        self.controls = []

    def handle_starttag(self, tag, attrs):
        self.controls.append((tag, dict(attrs)))

    def values(self, key):
        return [attrs[key] for _, attrs in self.controls if key in attrs]


class NavigationTest(unittest.TestCase):
    def test_language_defaults_to_english_before_scripts_run(self):
        with tempfile.TemporaryDirectory() as history:
            for edition in ("Python", "R"):
                client = create_app(edition, history_dir=history).test_client()
                for query in ("", "?lang=en", "?lang=unknown", "?lang=zh"):
                    with self.subTest(edition=edition, query=query):
                        page = client.get("/" + query, headers={"Accept-Language":"zh-CN"}).get_data(as_text=True)
                        ui = Workspace()
                        ui.feed(page)
                        link, = [attrs for tag, attrs in ui.controls
                                 if tag == "a" and attrs.get("id") == "onlineGuide"]
                        prefix = "zh/" if query == "?lang=zh" else ""
                        self.assertEqual(link["href"], f"https://tabcompass.github.io/{prefix}workbench.html")
                        self.assertEqual(link["target"], "_blank")
                        self.assertIn("noreferrer", link["rel"].split())
                        if query == "?lang=zh":
                            self.assertIn('<html lang="zh-CN">', page)
                            self.assertIn('<option value="zh" selected>中文</option>', page)
                            self.assertIn('>模型评估</span>', page)
                        else:
                            self.assertIn('<html lang="en">', page)
                            self.assertIn('<option value="en" selected>English</option>', page)
                            self.assertIn('>Model evaluation</span>', page)

    def test_library_filters_model_lists_and_imports(self):
        with tempfile.TemporaryDirectory() as history:
            for edition in ("Python", "R"):
                with self.subTest(edition=edition):
                    client = create_app(edition, history_dir=history).test_client()
                    ui = Workspace()
                    ui.feed(client.get("/").get_data(as_text=True))
                    names = {a.get("id"): tag for tag, a in ui.controls if a.get("id")}
                    self.assertEqual(names["datasetCards"], "div")
                    for name in ("dataAccess", "dataTask", "dataSize", "dataDomain",
                                 "libraryDevice", "libraryTask", "modelCategory"):
                        self.assertEqual(names[name], "select")
                    self.assertEqual(names["modelAccess"], "div")
                    self.assertEqual(ui.values("data-access"), ["all", "ready", "setup"])
                    self.assertEqual([a["data-access"] for _, a in ui.controls
                                      if "data-access" in a and a["aria-pressed"] == "true"], ["all"])
                    self.assertEqual(names["storageDialog"], "dialog")
                    self.assertEqual(names["setupDialog"], "dialog")
                    self.assertEqual(names["closeSetup"], "button")
                    self.assertEqual(names["openModelStorage"], "button")
                    for name in ("resetModelFilters", "applyModels", "showAllModels"):
                        self.assertEqual(names[name], "button")
                    self.assertEqual(names["modelSelection"], "div")
                    self.assertEqual(names["moreModelFilters"], "details")
                    for family in ("foundation", "neural", "traditional"):
                        self.assertEqual(names[family + "Cards"], "tbody")
                    self.assertNotIn("modelFormat", names)
                    self.assertEqual(names["modelFile"], "input")
                    self.assertIn(".onnx,.npz,.safetensors", ui.values("accept"))
                    self.assertEqual(names["openModelImport"], "button")
                    self.assertIn("modelImport", ui.values("aria-controls"))
                    for asset in ("models.js", "model-picker.js", "model-requirements.js", "models.css",
                                  "model-hints.js", "model-storage.js", "model-plan.js", "datasets.js", "datasets.css"):
                        with client.get("/assets/" + asset) as response:
                            self.assertEqual(response.status_code, 200, asset)

    def test_bilingual_guide_and_export_destination(self):
        with tempfile.TemporaryDirectory() as history:
            for edition in ("Python", "R"):
                with self.subTest(edition=edition):
                    client = create_app(edition, history_dir=history).test_client()
                    page = client.get("/").get_data(as_text=True)
                    guide = Workspace()
                    guide.feed(page.split('id="guide" hidden>', 1)[1].split("</main>", 1)[0])
                    self.assertIn("mailto:nofish@zju.edu.cn", guide.values("href"))
                    self.assertIn("https://github.com/TabCompass/TabCompass/issues", guide.values("href"))
                    for section in ("quickStart", "guideBasics", "guideAdvanced", "guideFaq"):
                        self.assertIn(section, guide.values("id"))
                    pairs = [(attrs["data-zh"], attrs["data-en"]) for _, attrs in guide.controls
                             if "data-zh" in attrs or "data-en" in attrs]
                    self.assertTrue(all(zh and en and zh != en for zh, en in pairs))
                    self.assertTrue(any("鸢尾花" in zh and "Iris" in en for zh, en in pairs))
                    self.assertTrue(any("Species" in zh and "Species" in en for zh, en in pairs))
                    details = [attrs for tag, attrs in guide.controls if tag == "details"]
                    self.assertIn("onnxGuide", [attrs.get("id") for attrs in details])
                    self.assertTrue(all("open" not in attrs for attrs in details))
                    self.assertEqual(len(details), sum(tag == "summary" for tag, _ in guide.controls))
                    # Each quick-start step and question links to its own operation.
                    actions = [(tag, attrs) for tag, attrs in guide.controls if "data-guide" in attrs]
                    questions = sum("guide-answer" in a.get("class", "").split() for _, a in guide.controls)
                    self.assertEqual(len(actions), 4 + questions)
                    self.assertTrue(all(tag == "button" and a.get("type") == "button" for tag, a in actions))
                    self.assertTrue({"features", "split", "comparison", "predictions", "distribution", "inference",
                                     "history", "predict", "custom"} <= set(guide.values("data-guide")))
                    self.assertNotIn("reuse", guide.values("data-guide"))
                    with client.get("/assets/guide.js") as script:
                        self.assertEqual(script.status_code, 200)

    def test_primary_and_nested_destinations(self):
        with tempfile.TemporaryDirectory() as history:
            for edition in ("Python", "R"):
                with self.subTest(edition=edition):
                    client = create_app(edition, history_dir=history).test_client()
                    page = client.get("/")
                    self.assertEqual(page.status_code, 200)
                    ui = Workspace()
                    ui.feed(page.get_data(as_text=True))
                    self.assertEqual(ui.values("data-section"), ["workbench", "predict", "library", "guide"])
                    self.assertEqual(ui.values("data-library"), ["datasets", "models"])
                    self.assertEqual(ui.values("data-view"), ["data", "scores", "pred", "plots"])
                    ids = ui.values("id")
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertTrue({"predictForm", "predict-train", "predict-test", "predictRun"} <= set(ids))
                    self.assertFalse({"recipeBox", "exitRecipe", "predictRecipeHint"} & set(ids))
                    destinations = {"experiments", "interpretation", "historyButton", "backFromHistory",
                                    "backFromInterpretation", "openInterpretation", "diagnostics", "resultActions", "inferenceWorkspace"}
                    for attr in ("data-section", "data-library", "data-view", "data-goto"):
                        destinations.update(ui.values(attr))
                    self.assertFalse(destinations.difference(ids))
                    collapsed = {a.get("id") for tag, a in ui.controls if tag == "details" and "open" not in a}
                    self.assertTrue({"advancedSettings", "metricDetails"} <= collapsed)
