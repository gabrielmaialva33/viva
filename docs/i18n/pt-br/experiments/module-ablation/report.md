# Ablação de módulos

Data: 2026-12-31 · Código: `e1b6183` · Comando: [`run.sh`](../../../../../experiments/module-ablation/run.sh) · Critérios: [nenhum definido antes da rodada](prereg.md)

Quais módulos mudam o que uma alma faz? Juntos, eles produzem algo que não produzem
sozinhos? Saída bruta: [`module_ablation.csv`](../../../../../experiments/module-ablation/module_ablation.csv).

```bash
gleam run -- modules --seeds=20 --seconds=1800 --souls=8 --first-seed=1
```

Desde `eda7a18`, o comando também imprime `late_hostile_share` e ordena as linhas de outro jeito. Das 331 linhas
salvas, 330 saem iguais; a sobrevivência de `MBRC` difere em 0.00001 por causa da ordem de uma soma em ponto flutuante.

<!-- live: module-ablation -->

## Desenho do experimento

- Fatorial 2^4 com memória (M), corpo (B), ressonância (R) e cúspide (C). Com tudo desligado, sobra um modelo
  afetivo simples de Ornstein-Uhlenbeck.
- 20 seeds, 8 almas, 30 minutos simulados a 10 Hz, ruído com sigma 0.05. Todas as condições usam as mesmas sequências
  aleatórias, então os efeitos são pareados. A unidade de análise é a seed. Não reutilizei as seeds do piloto.
- **Campo:** quatro lugares, seguros ou hostis, com ou sem comida. O único motivo para uma alma ir embora é o prazer
  dela estar abaixo da própria média móvel. A decisão não consulta nenhum módulo.
- **Trauma:** três golpes `NearDeath`, em comparação com uma gêmea com o mesmo ruído e sem golpes.
- **Controle (`MBRC*`):** a alma completa, com lembranças, mas para ela todos os lugares são iguais.
- São 150 contrastes fatoriais, então só considero que há efeito quando |t| > 4.

## Resultados

| | Só OU | Alma completa | Alma completa, sem distinguir lugares |
|---|---|---|---|
| Tempo em lugares hostis | 32.8% | 22.5% | 29.3% |
| Ferimentos por hora | 59.0 | 43.7 | 55.0 |
| Saiu de um lugar hostil antes de se machucar | 49.7% | 53.2% | 46.6% |
| Fração do período em que sobreviveu | 75.5% | 83.9% | 83.3% |
| Segundos para se recuperar do trauma | 60 | 699 | 699 |

Efeitos principais (média das diferenças entre ligado e desligado, com erro padrão):

| Módulo | Efeito |
|---|---|
| Memória | Tempo em lugares hostis -7.3 ± 0.3 pontos, ferimentos -11.7 ± 0.7 por hora. O trauma dura 642 ± 23 s a mais, e voltar ao lugar dói de novo. |
| Corpo | Humor +0.102 ± 0.003, tempo em lugares hostis -3.1 ± 0.4 pontos. |
| Cúspide | Sobrevivência +9.6 ± 0.9 pontos, dano duradouro do trauma -0.015 ± 0.001. |
| Ressonância | Nenhum efeito no comportamento. O contágio de 0.0002 no prazer é mensurável e desprezível. |

O controle que não distingue os lugares perde o benefício da memória (6.8 ± 0.6 pontos a mais de tempo em lugares
hostis). Então as almas evitam certos lugares porque se lembram deles, não porque o passado mudou o humor delas em geral.

## O que isso não mostra

- **Nada de emergência.** Nenhuma interação passou do limite em qualquer dos desfechos de campo: aqui os efeitos dos
  módulos se somam, não se combinam. A que chegou mais perto foi a da memória com a cúspide na sobrevivência
  (+2.3 ± 0.7 pontos, t = 3.2). As que passaram são todas pequenas e do protocolo de trauma.
- A memória reduz a sobrevivência em 5.7 ± 2.0 pontos (t = -2.9). Fica abaixo do limite, mas é um alerta: menos
  ferimentos não significaram vidas mais longas.
- Parte do resultado da cúspide vem da própria regra: ela inverte o prazer perto de -0.6 e o desespero mata em -0.7.
- Um mundo, uma regra de decisão e um conjunto de parâmetros. Não testei narrativa, imprinting, modelo de si mesma,
  HRR nem glifos RVQ porque não influenciam a emoção.
