# Cura: pré-registro

Data: 2026-12-31. Resultados: [`report.md`](report.md).

O texto a seguir é o arquivo original de critérios, copiado sem alterações. Acrescentei a última linha às 12:06,
antes da segunda rodada.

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

## Procedência

- Mantive o arquivo fora do repositório e o copiei para cá depois dos resultados. O git não comprova a ordem;
  as evidências são as marcas de tempo do arquivo e o hash registrado antes da primeira rodada.
- SHA-256 antes da primeira rodada, sem a última linha:
  `aae8e5b2a3368112ddd1ebd49caf0b7df9adc16fa20a70c4961f77eabffe64e2`. Registrei os primeiros 16 dígitos na época.
- SHA-256 do texto completo acima: `7ce6849cdec49de459a922eb18fd07ab7ec67a86492e0854a6ddcaa0ef16a632`.
- Quando fiz a segunda rodada, já conhecia os resultados da primeira. Mantive os critérios e as constantes; as
  seeds eram novas, e a revisão do código tinha mudado o comportamento e duas métricas.
