import pathlib
import unittest


class RepositoryBoundaryTests(unittest.TestCase):
    def test_private_project_material_is_absent(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        forbidden_names = {"Environment", "Dataset", "Algorithms"}
        self.assertFalse(
            any(path.name in forbidden_names for path in root.rglob("*"))
        )
        self.assertFalse(any(root.rglob("*.png")))
        self.assertFalse(any(root.rglob("*.csv")))

        source_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in root.rglob("*.py")
        )
        self.assertNotIn("from " + "Environment", source_text)
        self.assertNotIn("import " + "Environment", source_text)
        self.assertNotIn("LEO_" + "CellFree_Code", source_text)

    def test_release_metadata(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        self.assertTrue((root / "CITATION.cff").is_file())
        self.assertTrue((root / "COPYRIGHT").is_file())
        self.assertFalse((root / "LICENSE").exists())


if __name__ == "__main__":
    unittest.main()
