import unittest

from copra.ui_state import change_source, clear_photo, initialize_state, sync_photo


class AssessmentStateTests(unittest.TestCase):
    def setUp(self):
        self.state = {"dark_mode": True}
        initialize_state(self.state)

    def assess(self, data=b"first photo", source="Upload"):
        sync_photo(self.state, source, data)
        self.state["copra_scores"] = {"very dry": .7, "semi-dry": .2, "wet": .1}
        self.state["copra_error"] = "previous error details"

    def test_same_content_preserves_result_across_reruns_and_theme_changes(self):
        self.assess()
        scores = self.state["copra_scores"]
        generation = self.state["copra_capture_generation"]
        self.state["dark_mode"] = False
        initialize_state(self.state)
        self.assertFalse(sync_photo(self.state, "Upload", b"first photo"))
        self.assertIs(self.state["copra_scores"], scores)
        self.assertEqual(self.state["copra_error"], "previous error details")
        self.assertEqual(self.state["copra_capture_generation"], generation)
        self.assertFalse(self.state["dark_mode"])

    def test_changed_bytes_clear_old_result_and_error(self):
        self.assess()
        old_identity = self.state["copra_photo_identity"]
        self.assertTrue(sync_photo(self.state, "Upload", b"replacement photo"))
        self.assertNotEqual(self.state["copra_photo_identity"], old_identity)
        self.assertIsNone(self.state["copra_scores"])
        self.assertIsNone(self.state["copra_error"])

    def test_invalid_replacement_bytes_also_clear_old_assessment(self):
        self.assess()
        self.assertTrue(sync_photo(self.state, "Upload", b"not an image"))
        self.assertIsNone(self.state["copra_scores"])
        self.assertIsNone(self.state["copra_error"])

    def test_native_capture_removal_clears_assessment(self):
        self.assess()
        self.assertTrue(sync_photo(self.state, "Upload", None))
        self.assertIsNone(self.state["copra_photo_identity"])
        self.assertIsNone(self.state["copra_scores"])
        self.assertIsNone(self.state["copra_error"])
        self.assertFalse(sync_photo(self.state, "Upload", None))

    def test_same_bytes_from_different_source_are_a_new_assessment(self):
        self.assess()
        old_identity = self.state["copra_photo_identity"]
        generation = self.state["copra_capture_generation"]
        self.assertTrue(sync_photo(self.state, "Camera", b"first photo"))
        self.assertNotEqual(self.state["copra_photo_identity"], old_identity)
        self.assertGreater(self.state["copra_capture_generation"], generation)
        self.assertIsNone(self.state["copra_scores"])

    def test_round_trip_source_switch_rotates_capture_keys_without_restoring_photo(self):
        self.assess()
        upload_generation = self.state["copra_capture_generation"]
        self.assertTrue(change_source(self.state, "Camera"))
        camera_generation = self.state["copra_capture_generation"]
        self.assertTrue(change_source(self.state, "Upload"))
        self.assertGreater(camera_generation, upload_generation)
        self.assertGreater(self.state["copra_capture_generation"], camera_generation)
        self.assertIsNone(self.state["copra_photo_identity"])
        self.assertIsNone(self.state["copra_scores"])
        self.assertFalse(change_source(self.state, "Upload"))

    def test_clear_resets_capture_and_assessment_but_preserves_theme_and_source(self):
        self.assess()
        generation = self.state["copra_capture_generation"]
        clear_photo(self.state)
        self.assertEqual(self.state["copra_capture_generation"], generation + 1)
        self.assertEqual(self.state["copra_source"], "Upload")
        self.assertIsNone(self.state["copra_photo_identity"])
        self.assertIsNone(self.state["copra_scores"])
        self.assertIsNone(self.state["copra_error"])
        self.assertTrue(self.state["dark_mode"])

    def test_clear_then_readding_same_photo_does_not_restore_scores(self):
        self.assess()
        clear_photo(self.state)
        self.assertTrue(sync_photo(self.state, "Upload", b"first photo"))
        self.assertIsNone(self.state["copra_scores"])

    def test_identity_keeps_hash_without_retaining_image_bytes(self):
        sync_photo(self.state, "Upload", b"photo bytes")
        source, digest = self.state["copra_photo_identity"]
        self.assertEqual(source, "Upload")
        self.assertEqual(len(digest), 64)
        self.assertNotIn(b"photo bytes", self.state.values())


if __name__ == "__main__":
    unittest.main()
