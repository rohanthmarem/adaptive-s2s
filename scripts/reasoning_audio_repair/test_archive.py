import io
import struct
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import archive, footer, riff
from .common import Rejected, rank, sha


def waveform(tick):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(struct.pack("<h", tick) * 12)
    return stream.getvalue()


def parquet(audio=waveform, fault=None, with_criteria=True):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    selected = [i % 3 == 0 and i < 351 for i in range(452)]
    lengths = [3 + (i // 3) % 6 if chosen else 0 for i, chosen in enumerate(selected)]
    if fault == "sparse":
        planned = iter([3, 4, 7, 8] + [6] * 13 + [5] * 100)
        lengths = [next(planned) if chosen else 0 for chosen in selected]
    columns = {"id": [f"x{i}" for i in range(452)],
               "axis": ["voice_editing" if chosen else "other" for chosen in selected]}
    for number in range(1, 9):
        name = f"user_turn_{number}"
        data = audio(number)
        values = [data if n >= number else None if n else b"bad" for n in lengths]
        if fault == "extra" and number == 4:
            values[0] = data
        if fault == "missing" and number == 1:
            values[0] = None
        columns[name + "_audio"] = pa.array(
            [{"bytes": value, "path": "/invalid/never.wav"} for value in values],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        )
        columns[name + "_transcript"] = [f"question {i}/{number}" if n >= number else None
                                          for i, n in enumerate(lengths)]
        if number < 8:
            columns[f"assistant_turn_{number}_transcript"] = [
                f"answer {i}/{number}" if n > number else "future" for i, n in enumerate(lengths)
            ]
    if fault == "sparse":
        columns["assistant_turn_2_transcript"][0] = None
    if with_criteria:
        columns["rubric"] = ['["expected one","expected two"]' if chosen else "invalid" for chosen in selected]
    sink = io.BytesIO()
    pq.write_table(pa.table(columns), sink, row_group_size=10, compression=None)
    return sink.getvalue()


class Projection:
    def __init__(self, reader):
        self.reader = reader
        self.metadata = reader.metadata
        self.projections = set()

    def iter_batches(self, **kwargs):
        if kwargs["batch_size"] != 1 or kwargs["use_threads"] or len(kwargs["row_groups"]) != 1:
            raise AssertionError("unbounded read")
        self.projections.add(tuple(kwargs["columns"]))
        return self.reader.iter_batches(**kwargs)


class ArchiveTest(unittest.TestCase):
    def test_synthetic_nested_round_trip(self):
        data = parquet()
        size = struct.unpack("<I", data[-8:-4])[0]
        summary = footer.inspect(data[-size - 8:])
        self.assertEqual(len(summary["groups"]), 46)
        with TemporaryDirectory() as directory, patch.dict(archive.SOURCE, bytes=len(data), sha256=sha(data)):
            folder = Path(directory)
            path = folder / "fixture.parquet"
            path.write_bytes(data)
            with archive.verified_archive(path, summary) as reader, patch.object(archive, "WORK", folder), \
                    patch.object(archive, "RESERVE", 0):
                projected = Projection(reader)
                index = archive.census(projected, summary)
                self.assertEqual(projected.projections, {("id", "axis")})
                self.assertEqual(len(index), 117)
                self.assertEqual(index[-1], [34, 8, rank("task", "x348")])
                costs = archive.projection_cost(summary, index)
                self.assertEqual(costs["audio_upper"]["groups"], 35)
                expected = riff.inspect(projected, summary, index)
                records, stored = archive.prepare(projected, summary, index, expected)
                self.assertEqual(len(records), 117)
                self.assertEqual(stored, sum(len(waveform(i)) for i in range(1, 9)))
                self.assertEqual(len(list((folder / "waves").iterdir())), 8)
                self.assertEqual(records[rank("task", "x15")]["reference"][-1], "question 15/8")
                self.assertEqual(records[rank("task", "x0")]["prior"], ["answer 0/1", "answer 0/2"])
                self.assertNotIn("future", str(records))
                self.assertNotIn("never.wav", str(records))
                self.assertNotIn("rubric", {c for fields in projected.projections for c in fields})
                for fields in projected.projections:
                    if any("audio" in name for name in fields):
                        self.assertEqual(len(fields), 1)
                        self.assertTrue(fields[0].endswith(".bytes"))
                labels = archive.read_criteria(projected, summary, index)
                self.assertEqual(set(labels), set(records))
                self.assertTrue(all(s == ["expected one", "expected two"] for s in labels.values()))
            path.write_bytes(data[:-1] + b"\0")
            with self.assertRaisesRegex(Rejected, "source_digest"), archive.verified_archive(path, summary):
                self.fail()

    def test_never_materialize_final_assistant(self):
        def prior():
            yield "first"
            yield "second"
            raise AssertionError("future assistant")

        result = archive.history(["user", "user", "user"], prior())
        self.assertEqual(result["prior"], ["first", "second"])


if __name__ == "__main__":
    unittest.main()
