"""Tests of the pure parts of the demos: the request shapes and the scorers. They run with no nagaya."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import demo_swarm  # noqa: E402
import demo_swarm_cartridges  # noqa: E402
import nagaya_client  # noqa: E402


class Shapes(unittest.TestCase):
    def test_a_cartridge_part_names_the_id_and_the_source_digest_of_an_export(self):
        exported = {"id": "blake3:" + "a" * 64, "source_digest": "blake3:" + "b" * 64, "tokens": 9}
        self.assertEqual(
            nagaya_client.cartridge(exported),
            {"type": "cartridge", "id": exported["id"], "source_digest": exported["source_digest"]},
        )

    def test_the_content_drop_removes_the_header_and_the_end_marker_of_a_message(self):
        self.assertEqual(nagaya_client.CONTENT_DROP, {"drop_start": 2, "drop_end": 1})

    def test_snap_is_set_only_when_asked(self):
        self.assertNotIn("snap", nagaya_client.user("x"))
        self.assertTrue(nagaya_client.assistant("x", snap=True)["snap"])


class Scorers(unittest.TestCase):
    def test_the_swarm_check_needs_the_cause_of_each_member(self):
        self.assertEqual(demo_swarm.hits("Restore the heap; move the audit write off the path."), {"A": True, "B": True})
        # A guess of a synchronous query is not the audit write of member B.
        self.assertEqual(demo_swarm.hits("A new synchronous DB query."), {"A": False, "B": False})

    def test_an_excerpt_runs_from_its_start_line_to_its_end_line(self):
        body = demo_swarm_cartridges.excerpt(
            "crates/nagaya-mk-inkling2-bmg/src/cartridge.rs", "/// Validate an artifact", "#[cfg(test)]"
        )
        self.assertTrue(body.startswith("/// Validate an artifact"))
        self.assertNotIn("#[cfg(test)]", body)
        self.assertIn("pub fn mount(", body)


if __name__ == "__main__":
    unittest.main()
