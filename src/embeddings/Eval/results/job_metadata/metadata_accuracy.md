# Độ đúng metadata job (100 JD gán tay: 60 LinkedIn, 40 VN)

precision = đúng / số job hệ thống trả giá trị; recall = đúng / số job JD có ghi. Nhãn: embeddings/Eval/results/job_metadata/labels.csv.

## all

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.95 | 0.76 | 0.84 | 19 | 20 | 25 |
| work_mode | 0.85 | 0.88 | 0.86 | 22 | 26 | 25 |
| years_required | 0.85 | 0.80 | 0.82 | 47 | 55 | 59 |
| education | 0.95 | 0.95 | 0.95 | 57 | 60 | 60 |
| salary | 0.91 | 0.91 | 0.91 | 32 | 35 | 35 |

## intl

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.93 | 0.70 | 0.80 | 14 | 15 | 20 |
| work_mode | 0.83 | 0.88 | 0.86 | 15 | 18 | 17 |
| years_required | 0.72 | 0.62 | 0.67 | 18 | 25 | 29 |
| education | 0.94 | 0.94 | 0.94 | 32 | 34 | 34 |
| salary | 0.87 | 0.87 | 0.87 | 20 | 23 | 23 |

## vn

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 1.00 | 1.00 | 1.00 | 5 | 5 | 5 |
| work_mode | 0.88 | 0.88 | 0.88 | 7 | 8 | 8 |
| years_required | 0.97 | 0.97 | 0.97 | 29 | 30 | 30 |
| education | 0.96 | 0.96 | 0.96 | 25 | 26 | 26 |
| salary | 1.00 | 1.00 | 1.00 | 12 | 12 | 12 |

## Lỗi (pred ≠ gold)

| job_id | title | trường | hệ thống | nhãn |
|---|---|---|---|---|
| 3889773910 | Content Writer | education | bachelor | None |
| 3904362744 | Resource Efficiency Manager - 1898182 | employment_type | None | full-time |
| 3904362744 | Resource Efficiency Manager - 1898182 | years_required | 12.0 | 5.0 |
| 3902396749 | Lead DevOps Automation Engineer | employment_type | None | contract |
| 3903826926 | Account Executive | years_required | 25.0 | None |
| 3902753830 | Engineering Technician | years_required | None | 1.0 |
| 3900952431 | Corporate Staff Accountant | education | None | bachelor |
| 3905881363 | Corporate Counsel | years_required | 5.0 | 3.0 |
| 3902821819 | Bilingual Healthcare CSR (Spanish/English - Remote | years_required | None | 1.0 |
| 3901693845 | Medical Technologist / Medical Lab Tech - Hancock  | work_mode | remote | None |
| 3905376332 | Assembler / Tester 2 (Laminations) | years_required | None | 1.0 |
| 3901936308 | Become a State Farm Agent - Assignment of existing | employment_type | None | contract |
| 3905295207 | Customer Enablement and Content Specialist (Contra | work_mode | None | remote |
| 3901939422 | Sr. E &I Engineering Design tech 2443) | years_required | None | 10.0 |
| 3904391531 | Technical Product Owner | employment_type | None | contract |
| 3904391531 | Technical Product Owner | years_required | 20.0 | None |
| 3904391531 | Technical Product Owner | salary | None | {'min': 70.0, 'max': 75.0, 'currency': 'USD', 'period': 'hour'} |
| 3898174407 | Quality Lab Analyst – Sensory Lab | years_required | 2.0 | None |
| 3906252821 | Transporter (40 hours/week on 2nd Shift) | employment_type | None | full-time |
| 3904002252 | Community Sales Representative | MTS| Bilingual Sp | years_required | None | 1.0 |
| 3903816599 | Process Control Technician II Metals Lab 2nd Shift | years_required | None | 1.0 |
| 3901380023 | Associate Director, Marketing and Engagement | years_required | None | 3.0 |
| 3901380023 | Associate Director, Marketing and Engagement | salary | {'min': 40.0, 'max': 40.0, 'currency': 'USD', 'period': 'month'} | None |
| 3904960045 | Support Specialist | employment_type | temporary | None |
| 3895254246 | Staff Accountant | salary | {'min': 70000.0, 'max': 70000.0, 'currency': 'USD', 'period': 'year'} | {'min': 70000.0, 'max': 100000.0, 'currency': 'USD', 'period': 'year'} |
| 3902878641 | Accounting Specialist | work_mode | remote | None |
| 3902878641 | Accounting Specialist | salary | {'min': 63500.0, 'max': 63500.0, 'currency': 'USD', 'period': 'year'} | {'min': 53975.0, 'max': 73025.0, 'currency': 'USD', 'period': 'year'} |
| 3891251152 | Propulsion Engineer II - Launch Vehicle Engine Int | education | None | bachelor |
| 3906233218 | Audio Visual Helpdesk Support Agent (Bilingual) | years_required | 1.0 | None |
| 3886880767 | Outside Sales Representative (Entry Level) | employment_type | None | full-time |
| 3900069875 | Licensed Vocational Nurse LVN - Per Diem | years_required | None | 1.0 |
| 3894213083 | Human Resources Operations Specialist | education | bachelor | None |
| 3887876746 | EE-Project and Launch Manager | work_mode | onsite | None |
| 3887876746 | EE-Project and Launch Manager | years_required | 30.0 | 2.0 |
| 3884440724 | Summer Camp Director  | work_mode | None | onsite |
| itviec-java-developer-spring-oop-up-to-2000-techcom-securities-1036 | Java Developer Spring, OOP Up to 2000 | years_required | 1.0 | None |
| itviec-data-leader-mymind-5956 | Data Leader | education | bachelor | None |
| itviec-ai-engineer-intern-8seneca-3514 | AI Engineer Intern | work_mode | hybrid | None |
| itviec-c-c-unity-cong-tac-vien-lam-viec-fulltime-tai-vp-dts-software-vietnam-4148 | C++/ C# Unity Cong tac vien lam viec fulltime tai  | work_mode | None | onsite |
| itviec-core-trading-system-specialist-oracle-sql-power-bi-shs-chung-khoan-sai-gon-ha-noi-5920 | Core Trading System Specialist Oracle, SQL, Power  | years_required | None | 5.0 |
| itviec-servicenow-javascript-fresher-dxc-vietnam-4352 | ServiceNow JavaScript Fresher | education | None | associate |
