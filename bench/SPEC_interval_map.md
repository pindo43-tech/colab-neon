# Challenge: `interval_map.py`

Implement a Python module `interval_map.py` exposing:

```python
class IntervalMap:
    def __init__(self) -> None: ...
    def set(self, start: int, end: int, value) -> None: ...
    def get(self, ts: int): ...
    def clear(self, start: int, end: int) -> None: ...
    def cover(self, start: int, end: int) -> list[tuple[int, int, object]]: ...
```

Semantics (half-open intervals `[start, end)`):

1. `set(start,end,value)`: requires integers, `start <= end`; `start == end` is a no-op. Assigns
   `value` to every `ts` with `start <= ts < end`. A later `set` **overwrites** earlier assignments
   only inside its own range; coverage outside is untouched. Setting `value=None` is equivalent to
   `clear` for that range.
2. `get(ts)`: returns the value covering `ts`, or `None` if uncovered.
3. `clear(start,end)`: removes coverage in `[start,end)`, leaving everything outside untouched.
4. `cover(start,end)`: returns contiguous, **merged** runs clipped to `[start,end)`, as
   `(a,b,value)` with `a < b`, sorted ascending, only for non-`None` values. Adjacent runs with the
   same value **must be merged into one tuple**.
5. Must be **thread-safe** for concurrent `set`/`get`/`clear`/`cover`.
6. Pure stdlib. No external deps. Must import cleanly.
