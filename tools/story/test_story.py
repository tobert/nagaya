"""Tests of the parts of run_story that need no nagaya: the script parser and the fact finder."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import run_story  # noqa: E402

SPEAKERS = ["ODILE", "QUILL"]
GOOD = "ODILE|thoughtful|Since 1871 this table has not paused.\nNARRATOR|neutral|The lamps sway.\n" \
       "CHOICE|Wait.\nCHOICE|Leave.\nCHOICE|Ask Quill."


class Parser(unittest.TestCase):
    def test_a_script_gives_its_lines_and_three_choices(self):
        lines, choices = run_story.parse_script(GOOD, SPEAKERS)
        self.assertEqual([l["speaker"] for l in lines], ["ODILE", "NARRATOR"])
        self.assertEqual(choices, ["Wait.", "Leave.", "Ask Quill."])

    def test_each_break_of_the_form_is_refused(self):
        for bad in [
            "",  # nothing
            GOOD.replace("ODILE|thoughtful|", "ODILE: "),  # not three fields
            GOOD.replace("ODILE|", "ABSALOM|"),  # a speaker not in the scene
            GOOD.replace("|thoughtful|", "|furious|"),  # a mood not in the list
            GOOD.replace("\nCHOICE|Ask Quill.", ""),  # two choices
            GOOD + "\nODILE|neutral|After the choices.",  # a line after the choices
        ]:
            with self.assertRaises(run_story.ScriptError, msg=bad):
                run_story.parse_script(bad, SPEAKERS)


class Facts(unittest.TestCase):
    def test_a_fact_is_found_on_its_line_as_a_whole_word(self):
        lines, _ = run_story.parse_script(GOOD, SPEAKERS)
        self.assertEqual(run_story.facts(lines, {"saltline": ["1871"], "odile": ["0417"]}),
                         [{"line": 0, "cartridge": "saltline", "words": "1871"}])
        self.assertEqual(run_story.facts([{"text": "In 18712 no."}], {"saltline": ["1871"]}), [])


if __name__ == "__main__":
    unittest.main()


class TurnLines(unittest.TestCase):
    def test_a_turn_line_keeps_the_written_mood_and_draws_the_nearest_listed_one(self):
        import run_turns

        row = run_turns.parse_line("ODILE|dry, worried|The count is wrong.", SPEAKERS)
        self.assertEqual((row["speaker"], row["mood"], row["mood_written"]), ("ODILE", "worried", "dry, worried"))
        self.assertEqual(run_turns.parse_line("QUILL|deadpan|I count.", SPEAKERS)["mood"], "neutral")
        with self.assertRaises(run_story.ScriptError):
            run_turns.parse_line("ABSALOM|amused|Not in this scene.", SPEAKERS)
        with self.assertRaises(run_story.ScriptError):
            run_turns.parse_line("ODILE|worried", SPEAKERS)


class SceneScripts(unittest.TestCase):
    def test_a_script_scene_names_speakers_by_any_word_of_their_name_and_keeps_moods(self):
        import run_journey

        names = {"quill": "Quill", "absalom": "Lord Absalom Thrane"}
        lines = run_journey.parse_script_text(
            '(…) The lamp gutters.\nQuill: "Sit."\n**Absalom (dry):** I am eating.\nThrane: (tired) No.',
            ["quill", "absalom"], names)
        self.assertEqual([(l["speaker"], l["mood_written"], l["text"]) for l in lines], [
            ("NARRATOR", "", "The lamp gutters."), ("QUILL", "", "Sit."), ("ABSALOM", "dry", "I am eating."),
            ("ABSALOM", "tired", "No.")])
        with self.assertRaises(run_story.ScriptError):
            run_journey.parse_script_text("Odile: Not here.", ["quill", "absalom"], names)
