# Độ đúng metadata job (100 JD gán tay: 60 LinkedIn, 40 VN)

precision = đúng / số job hệ thống trả giá trị; recall = đúng / số job JD có ghi. Nhãn: embeddings/Eval/results/job_metadata/labels.csv.

## all

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.53 | 0.80 | 0.63 | 20 | 38 | 25 |
| work_mode | 0.47 | 0.76 | 0.58 | 19 | 40 | 25 |
| years_required | 0.70 | 0.68 | 0.69 | 40 | 57 | 59 |
| education | 0.78 | 0.77 | 0.77 | 46 | 59 | 60 |
| salary | 0.85 | 0.80 | 0.82 | 28 | 33 | 35 |

## intl

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.57 | 0.80 | 0.67 | 16 | 28 | 20 |
| work_mode | 0.56 | 0.88 | 0.68 | 15 | 27 | 17 |
| years_required | 0.67 | 0.62 | 0.64 | 18 | 27 | 29 |
| education | 0.73 | 0.71 | 0.72 | 24 | 33 | 34 |
| salary | 0.83 | 0.83 | 0.83 | 19 | 23 | 23 |

## vn

| trường | P | R | F1 | đúng | hệ thống trả | JD có ghi |
|---|---|---|---|---|---|---|
| employment_type | 0.40 | 0.80 | 0.53 | 4 | 10 | 5 |
| work_mode | 0.31 | 0.50 | 0.38 | 4 | 13 | 8 |
| years_required | 0.73 | 0.73 | 0.73 | 22 | 30 | 30 |
| education | 0.85 | 0.85 | 0.85 | 22 | 26 | 26 |
| salary | 0.90 | 0.75 | 0.82 | 9 | 10 | 12 |

## Lỗi (pred ≠ gold)

| job_id | title | trường | hệ thống | nhãn |
|---|---|---|---|---|
| 3904429705 | Registered Nurse 2 CSO W&C's NICU/PICU Specialist | education | None | bachelor |
| 3889773910 | Content Writer | work_mode | hybrid | None |
| 3904362744 | Resource Efficiency Manager - 1898182 | years_required | 2 | 5.0 |
| 3904932581 | Extruder Operator II | employment_type | contract | None |
| 3889111221 | Quality Manager | years_required | 3 | 5.0 |
| 3905204755 | Area Sales Director - IgG4 (Southeast) Rare Diseas | work_mode | remote | None |
| 3905204755 | Area Sales Director - IgG4 (Southeast) Rare Diseas | education | phd | bachelor |
| 3899538967 | GC/MS Applications Chemist | education | None | bachelor |
| 3903826926 | Account Executive | employment_type | contract | None |
| 3903826926 | Account Executive | work_mode | remote | None |
| 3903826926 | Account Executive | years_required | 25 | None |
| 3903826926 | Account Executive | salary | {'min': 100.0, 'max': 110000.0, 'currency': 'USD', 'period': 'year'} | {'min': 100000.0, 'max': 110000.0, 'currency': 'USD', 'period': 'year'} |
| 3900959312 | Product UX/UI Designer | education | bachelor | None |
| 3902753830 | Engineering Technician | work_mode | remote | None |
| 3902753830 | Engineering Technician | years_required | None | 1.0 |
| 3905881363 | Corporate Counsel | employment_type | contract | None |
| 3905881363 | Corporate Counsel | education | master | None |
| 3902821819 | Bilingual Healthcare CSR (Spanish/English - Remote | years_required | None | 1.0 |
| 3901693845 | Medical Technologist / Medical Lab Tech - Hancock  | employment_type | temporary | full-time |
| 3901693845 | Medical Technologist / Medical Lab Tech - Hancock  | work_mode | remote | None |
| 3905208620 | PCE Carpenter Helper | employment_type | per-diem | None |
| 3905208620 | PCE Carpenter Helper | work_mode | remote | None |
| 3905376332 | Assembler / Tester 2 (Laminations) | employment_type | contract | None |
| 3901936308 | Become a State Farm Agent - Assignment of existing | employment_type | None | contract |
| 3894571546 | Cannabis Sales Support | years_required | 1 | None |
| 3885863979 | Dispatcher | education | associate | high school |
| 3905295207 | Customer Enablement and Content Specialist (Contra | employment_type | part-time | contract |
| 3905295207 | Customer Enablement and Content Specialist (Contra | work_mode | None | remote |
| 3901939422 | Sr. E &I Engineering Design tech 2443) | years_required | None | 10.0 |
| 3901939422 | Sr. E &I Engineering Design tech 2443) | education | master | high school |
| 3904391531 | Technical Product Owner | years_required | 10 | None |
| 3904391531 | Technical Product Owner | salary | None | {'min': 70.0, 'max': 75.0, 'currency': 'USD', 'period': 'hour'} |
| 3898174407 | Quality Lab Analyst – Sensory Lab | years_required | 1 | None |
| 3904002252 | Community Sales Representative | MTS| Bilingual Sp | years_required | None | 1.0 |
| 3904002252 | Community Sales Representative | MTS| Bilingual Sp | education | None | high school |
| 3902361945 | Staff Tax Accountant (Corporate) | employment_type | full-time | None |
| 3904964857 | Account Manager - Healthplans | employment_type | contract | None |
| 3903814783 | Sales Operations Intern | work_mode | onsite | None |
| 3902955090 | Financial Analyst- Mid #24138 | employment_type | full-time | None |
| 3902955090 | Financial Analyst- Mid #24138 | work_mode | remote | onsite |
| 3903816599 | Process Control Technician II Metals Lab 2nd Shift | years_required | None | 1.0 |
| 3901380023 | Associate Director, Marketing and Engagement | years_required | None | 3.0 |
| 3901380023 | Associate Director, Marketing and Engagement | education | master | bachelor |
| 3901380023 | Associate Director, Marketing and Engagement | salary | {'min': 40.0, 'max': 40.0, 'currency': 'USD', 'period': 'month'} | None |
| 3904960045 | Support Specialist | employment_type | contract | None |
| 3895254246 | Staff Accountant | education | None | bachelor |
| 3895254246 | Staff Accountant | salary | {'min': 70000.0, 'max': 70000.0, 'currency': 'USD', 'period': 'year'} | {'min': 70000.0, 'max': 100000.0, 'currency': 'USD', 'period': 'year'} |
| 3901644773 | Customer Excellence Director, Country Execution, L | education | master | bachelor |
| 3902878641 | Accounting Specialist | work_mode | hybrid | None |
| 3902878641 | Accounting Specialist | education | bachelor | associate |
| 3902878641 | Accounting Specialist | salary | {'min': 63500.0, 'max': 63500.0, 'currency': 'USD', 'period': 'year'} | {'min': 53975.0, 'max': 73025.0, 'currency': 'USD', 'period': 'year'} |
| 3891251152 | Propulsion Engineer II - Launch Vehicle Engine Int | work_mode | onsite | None |
| 3906233218 | Audio Visual Helpdesk Support Agent (Bilingual) | years_required | 1 | None |
| 3886880767 | Outside Sales Representative (Entry Level) | employment_type | None | full-time |
| 3900069875 | Licensed Vocational Nurse LVN - Per Diem | years_required | None | 1.0 |
| 3894213083 | Human Resources Operations Specialist | education | bachelor | None |
| 3887876746 | EE-Project and Launch Manager | employment_type | full-time | None |
| 3887876746 | EE-Project and Launch Manager | work_mode | onsite | None |
| 3887709528 | Talent Booker | years_required | 2 | 4.0 |
| 3905304502 | Manager, Digital User Experience (UX) | years_required | 2 | 5.0 |
| 3904432487 | Marketing Coordinator | work_mode | onsite | None |
| itviec-java-developer-spring-oop-up-to-2000-techcom-securities-1036 | Java Developer Spring, OOP Up to 2000 | years_required | 1 | None |
| itviec-data-leader-mymind-5956 | Data Leader | work_mode | remote | hybrid |
| itviec-data-leader-mymind-5956 | Data Leader | years_required | 2 | 7.0 |
| itviec-data-leader-mymind-5956 | Data Leader | education | master | None |
| itviec-ai-engineer-intern-8seneca-3514 | AI Engineer Intern | work_mode | remote | None |
| itviec-ai-engineer-intern-8seneca-3514 | AI Engineer Intern | salary | {'min': 3000000.0, 'max': 3000000.0, 'currency': 'USD', 'period': 'month'} | {'min': 3000000.0, 'max': 3000000.0, 'currency': 'VND', 'period': 'month'} |
| itviec-technical-scrum-master-gotymex-5616 | Technical Scrum Master | education | master | None |
| itviec-senior-database-administrator-postgresql-aws-aurora-katalon-0119 | Senior Database Administrator PostgreSQL/AWS/Auror | work_mode | hybrid | None |
| itviec-c-c-unity-cong-tac-vien-lam-viec-fulltime-tai-vp-dts-software-vietnam-4148 | C++/ C# Unity Cong tac vien lam viec fulltime tai  | employment_type | internship | full-time |
| itviec-c-c-unity-cong-tac-vien-lam-viec-fulltime-tai-vp-dts-software-vietnam-4148 | C++/ C# Unity Cong tac vien lam viec fulltime tai  | work_mode | None | onsite |
| itviec-devops-engineer-kubernetes-aws-ci-cd-ol-vietnam-4344 | DevOps Engineer Kubernetes, AWS, CI/CD | years_required | 2 | 3.0 |
| itviec-qa-lead-automation-test-java-python-sql-jmeter-unity-sport-jsc-0025 | QA Lead Automation Test, Java, Python, SQL, JMeter | years_required | 1 | 4.0 |
| itviec-data-engineer-sql-nosql-hadoop-python-java-vietinbank-1250 | Data Engineer SQL, NoSQL, Hadoop, Python, Java | education | None | bachelor |
| itviec-core-trading-system-specialist-oracle-sql-power-bi-shs-chung-khoan-sai-gon-ha-noi-5920 | Core Trading System Specialist Oracle, SQL, Power  | years_required | None | 5.0 |
| itviec-core-trading-system-specialist-oracle-sql-power-bi-shs-chung-khoan-sai-gon-ha-noi-5920 | Core Trading System Specialist Oracle, SQL, Power  | education | None | bachelor |
| itviec-test-automation-engineer-simpson-strong-tie-vietnam-4435 | Test Automation Engineer | work_mode | onsite | None |
| itviec-senior-technical-project-manager-lhv-software-4955 | Senior Technical Project Manager | work_mode | remote | hybrid |
| itviec-senior-technical-project-manager-lhv-software-4955 | Senior Technical Project Manager | education | master | None |
| itviec-network-engineer-firewall-system-admin-it-support-saigon-new-port-0340 | Network Engineer Firewall, System Admin, IT Suppor | employment_type | internship | None |
| itviec-network-engineer-firewall-system-admin-it-support-saigon-new-port-0340 | Network Engineer Firewall, System Admin, IT Suppor | work_mode | remote | None |
| itviec-odoo-developer-python-sql-mysql-postgresql-sonha-corp-5645 | Odoo Developer Python, SQL, MySQL, PostgreSQL | years_required | 5 | 1.5 |
| itviec-odoo-developer-python-sql-mysql-postgresql-sonha-corp-5645 | Odoo Developer Python, SQL, MySQL, PostgreSQL | salary | None | {'min': 17000000.0, 'max': 25000000.0, 'currency': 'VND', 'period': 'month'} |
| itviec-servicenow-javascript-fresher-dxc-vietnam-4352 | ServiceNow JavaScript Fresher | education | None | associate |
| vietnamworks-2106271 | Chuyên Viên Quản Lý Đại Lý (Bất động sản) | employment_type | contract | None |
| vietnamworks-2106743 | Kỹ Sư Điện (Chấp Nhận Sinh Viên Mới RA Trường) | work_mode | remote | hybrid |
| vietnamworks-2106835 | Giám Đốc Dịch Vụ Khách Hàng | years_required | 1 | 3.0 |
| vietnamworks-2106690 | [Hải Phòng] Nhân Viên Văn Phòng (Tiếng Anh) | Lươn | salary | None | {'min': None, 'max': 800.0, 'currency': 'USD', 'period': 'month'} |
| vietnamworks-2106321 | [Cần Thơ] Kỹ Sư Kinh Doanh Dự Án HVAC | employment_type | contract | None |
| vietnamworks-1946960 | [Hanoi/ Hai Phong/immediately] Country Key Account | employment_type | contract | None |
| vietnamworks-1946960 | [Hanoi/ Hai Phong/immediately] Country Key Account | work_mode | remote | None |
| vietnamworks-2107134 | Kế Toán Trưởng| Thái Nguyên | years_required | 3 | 5.0 |
| vietnamworks-2106344 | Head of Finance & Accounting | years_required | 5 | 10.0 |
| vietnamworks-2106331 | Procurement & Administration Executive | employment_type | contract | None |
| vietnamworks-2106576 | Chuyên viên Ecommerce (Ecom Executive Merchandise  | work_mode | onsite | None |
| vietnamworks-2106576 | Chuyên viên Ecommerce (Ecom Executive Merchandise  | education | bachelor | associate |
