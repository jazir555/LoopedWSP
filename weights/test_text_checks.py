"""Checks of the BIG-Bench Hard answer checks. Run with python test_text_checks.py."""
import unittest

import run


class TestTextChecks(unittest.TestCase):
    def test_answers(self):
        for name, text, want in (("boolean_expressions", "( ( False ) ) or ( True ) is", "True"),
                                 ("boolean_expressions", "not ( True ) and ( True ) is", "False"),
                                 ("boolean_expressions", "True and not not ( not False ) is", "True"),
                                 ("dyck_languages", "Close the brackets. Input: [ { [ ( ) ] }", "]"),
                                 ("dyck_languages", "Close the brackets. Input: [ { [ ( <", "> ) ] } ]")):
            self.assertEqual(run.truth_text(name, text), want)
            net = run.load(name)
            io = net["cfg"]["io"]
            self.assertEqual(run.answer(name, io, run.generate(net, run.prompt(name, io, text))).strip(), want)

    def test_unreadable_text(self):
        for name, text in (("boolean_expressions", "exit ( ) is"), ("boolean_expressions", "True ( ) is"),
                           ("boolean_expressions", "( True is"), ("boolean_expressions", "TrueFalse is"),
                           ("dyck_languages", "Input: ( ]"),
                           ("web_of_lies", "True is")):
            self.assertIsNone(run.truth_text(name, text))


if __name__ == "__main__":
    unittest.main()
