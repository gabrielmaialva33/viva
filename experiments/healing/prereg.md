# Healing: preregistration

Date: 2026-12-31. Results: [`report.md`](report.md).

The text below is the original criteria file, copied without changes. Its last line was added at 12:06, before the
second run.

```text
Fixed 2026-12-31T11:58:46-03:00 before the confirmatory run (seeds 101-140, 8 souls, 3600 s). Pilots used 9000-9303.
C1 ends@0.05: late_hostile_share rises, t > 4.
C2 stays@0.05 and stays@0.01: upper 95% bound of added hostile_share < 0.015.
C3 stays worlds: survival effect t > -2.5.
C4 recovery_seconds at least halves (drafted before any pilot; pilot suggests -34%, kept anyway).
C5 return_echo falls, t < -4.
No constant is changed after this run.
Second run 2026-12-31T12:06:10-03:00: seeds 201-240 after the code review fixes (behaviour and two metrics changed). Same criteria, no constant changed.
```

## Provenance

- The file was kept outside the repository and copied here after the results. Git does not prove the order; the
  evidence is the file's timestamps and the hash recorded before the first run.
- SHA-256 before the first run, without the last line:
  `aae8e5b2a3368112ddd1ebd49caf0b7df9adc16fa20a70c4961f77eabffe64e2`. Its first 16 digits were recorded at the time.
- SHA-256 of the full text above: `7ce6849cdec49de459a922eb18fd07ab7ec67a86492e0854a6ddcaa0ef16a632`.
- The second run came after the results of the first were known. The criteria and constants stayed the same; the
  seeds were new, and the code review had changed the behaviour and two metrics.
