from nostrano.generate.queue import DISCARDED, WorkQueue


def test_queue_resumes_and_retries_errors(tmp_path):
    q = WorkQueue(tmp_path)
    q.complete("a", {"x": 1})
    q.complete("b", {"x": 2}, status=DISCARDED)
    q.fail("c", "timeout")

    reopened = WorkQueue(tmp_path)  # simulated restart
    assert reopened.pending(["a", "b", "c", "d"]) == ["c", "d"]
    reopened.complete("c", {"x": 3})
    assert set(WorkQueue(tmp_path).results()) == {"a", "b", "c"}
