# Xếp hạng CV theo JD của phiên

12 JD thật (2 mỗi ngành) x 60 CV thật Resume.csv (10 mỗi ngành, đọc bằng LLM lõi). CV đúng = cùng ngành với JD (10/60): nhãn thay thế cho độ phù hợp, không phải nhãn người chấm từng cặp. Xếp ngẫu nhiên: P@k = 0.167, AUC = 0,5.

| Cấu hình | P@5 | P@10 | nDCG@10 | MRR | AUC |
|---|---|---|---|---|---|
| session | 0.762 | 0.612 | 0.671 | 0.896 | 0.851 |
| no_half | 0.738 | 0.6 | 0.658 | 0.894 | 0.847 |
| parsed_only | 0.603 | 0.492 | 0.557 | 0.875 | 0.74 |
| text_only | 0.724 | 0.579 | 0.639 | 0.882 | 0.829 |

session = như phiên (toàn văn CV, gần giống nửa điểm); no_half = gần giống tính đủ điểm; parsed_only = chỉ hồ sơ đã đọc; text_only = bỏ bước so nghĩa; tiebreak = session + cosine CV-JD chỉ phá hoà; blend_x = điểm + x * cosine; sim_only = chỉ cosine.

## Từng JD (cấu hình session)

| Ngành | JD | Số kỹ năng JD | P@5 | P@10 | nDCG@10 | AUC | Điểm TB CV cùng ngành | Điểm TB CV khác ngành | CV 0 điểm |
|---|---|---|---|---|---|---|---|---|---|
| ACCOUNTANT | Staff Accountant (3884430719) | 10 | 1.0 | 0.755 | 0.826 | 0.96 | 0.24 | 0.049 | 29/60 |
| ACCOUNTANT | Staff Accountant (3884434097) | 6 | 0.8 | 0.665 | 0.736 | 0.914 | 0.392 | 0.11 | 24/60 |
| HR | Human Resources Generalist (3860843120) | 7 | 0.52 | 0.365 | 0.495 | 0.686 | 0.464 | 0.243 | 23/60 |
| HR | Human Resources Generalist (3889712715) | 8 | 1.0 | 0.85 | 0.895 | 0.985 | 0.281 | 0.018 | 42/60 |
| CHEF | Sous Chef (3885112310) | 8 | 0.4 | 0.34 | 0.406 | 0.706 | 0.138 | 0.054 | 34/60 |
| CHEF | Sous Chef (3885113151) | 6 | 0.79 | 0.62 | 0.67 | 0.732 | 0.25 | 0.173 | 1/60 |
| TEACHER | Elementary Music Teacher (3884811786) | 6 | 1.0 | 0.805 | 0.868 | 0.895 | 0.117 | 0.002 | 51/60 |
| TEACHER | Infant/Toddler/Preschool Teacher (3888022657) | 8 | 1.0 | 0.93 | 0.954 | 0.997 | 0.225 | 0.004 | 48/60 |
| INFORMATION-TECHNOLOGY | IT Support Specialist (3884443193) | 9 | 0.8 | 0.565 | 0.677 | 0.87 | 0.311 | 0.121 | 16/60 |
| INFORMATION-TECHNOLOGY | IT Support Specialist (3885853800) | 9 | 1.0 | 0.75 | 0.82 | 0.92 | 0.294 | 0.078 | 18/60 |
| SALES | Sales Representative (3884436765) | 6 | 0.49 | 0.355 | 0.365 | 0.81 | 0.417 | 0.232 | 8/60 |
| SALES | Sales Representative (3884931298) | 8 | 0.34 | 0.35 | 0.343 | 0.735 | 0.212 | 0.145 | 5/60 |
