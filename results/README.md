# Артефакты для проверки

| Серия | Что доступно в GitHub |
|---|---|
| [GSM8K, первый пилот](gsm8k-pilot/report/report.md) | Сводка, парные интервалы и кривые обучения |
| [GSM8K, расписания](gsm8k-ablations/lr-schedule/report.md) | Сводка, CSV валидации, графики и задания |
| [GSM8K, масштаб добавки](gsm8k-ablations/bridge-followup/report.md) | Сводка абляций и отчёт на тесте |
| [GSM8K, множитель 0,5](gsm8k-ablations/bridge-gate-test/report.md) | Сводка, сравнения и парные интервалы |
| [ARC-Challenge](arc-distillation/test-report.md) | Машинный отчёт, выбор чекпойнтов с SHA-256, график и задания |
| [BoolQ Yes/No](arc-boolq-transfer/report.md) и [BoolQ A/B](arc-boolq-letters/report.md) | Сводки и списки заданий |
| [ALCE/ASQA](arc-asqa-transfer/pilot-02/report-test.json) | Машинная сводка теста, результаты dev и задания |

Файлы перенесены из каталогов завершённых прогонов с сохранением
структуры. В CSV нормализованы окончания строк. В сводке GSM8K оставлены агрегаты и график. В записи выбора
чекпойнтов ARC сохранены относительные пути и контрольные суммы.

Полные трассы, входные датасеты, веса и логи хранятся на cHARISMa в
`~/hidden-states-between-llms/artifacts/<серия>/`. Пути конкретных прогонов
зафиксированы в [протоколах](../experiments/README.md).
