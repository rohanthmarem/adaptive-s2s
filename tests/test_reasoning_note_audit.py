import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from reasoning_note_asr import Word, competing_channels, match_words, negative, retained
from reasoning_note_integration import stub
from reasoning_note_overlap import Questions, Windows, normalized, one_edit


def word(text,t,channel=None):
    return Word(text,0,t,t+20,channel)


class Audit(unittest.TestCase):
    def test_anchor_survives_one_edit(self):
        text=tuple("abcdefghijkl")
        for j in range(12):
            variants=[text[:j]+text[j+1:],text[:j]+("x",)+text[j:],text[:j]+("x",)+text[j+1:]]
            for variant in variants:
                self.assertTrue(one_edit(text,variant))
                scan=Windows()
                scan.add(("a",0),text)
                scan.inspect(("b",8),variant,"train")
                self.assertIn(("a",0),scan.hits["train"])
        self.assertFalse(one_edit(text,tuple("abcdxxghijkl")))

    def test_duplicate_excludes_own_row_and_low_entropy(self):
        scan=Windows()
        scan.add(("a",3),("x",)*15)
        scan.add(("a",1),tuple("abcdefghijkl"))
        scan.inspect(("a",1),tuple("abcdefghijkl"),"test")
        self.assertFalse(scan.hits["same"])
        self.assertEqual(scan.boxes,1)

    def test_questions_and_negation(self):
        scan=Questions()
        scan.add(("a",2),"Is the bolt over eight feet tall?")
        scan.inspect(("c",3),"Is the bolt over eight feet tall?","val")
        self.assertTrue(scan.hits["val","exact"])
        self.assertTrue(scan.hits["val","near"])
        self.assertTrue(negative(normalized("didn’t")[0]))

    def test_match_one_to_one_and_best_error(self):
        r=[word("x",100),word("x",105)]
        self.assertEqual(match_words(r,[word("x",105)],10),{1:0})
        self.assertEqual(match_words(r,[word("x",95),word("x",100)],10),{0:0,1:1})
        self.assertEqual(match_words([word("not",0)],[word("now",0)],100),{})

    def test_unknown_time_and_overlap(self):
        rows=[word("no",30,"A"),word("yes",35,"B"),Word("not",0,None,None,"B")]
        self.assertEqual(competing_channels(rows),{0,1})
        self.assertEqual(match_words(rows,[word("not",20)],1000),{})
        r=retained({0,2},{0},rows,[word("no",30)],{0:0})
        self.assertEqual(r["negation_recall"],.5)
        self.assertEqual(r["available_recall"],1)

    def test_frame(self):
        self.assertTrue(stub(len,lambda s:len(s)+87)["special_escaped"])
