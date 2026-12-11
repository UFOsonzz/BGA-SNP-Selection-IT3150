"""Run the saved-result workflow. Training runners are explicit in src/."""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parent
STEPS={'verify':['verify_submission'],'analyze':['week8_statistics','project_diagrams'],
       'report':['project1_final_report'],'slides':['build_final_slides']}
p=argparse.ArgumentParser(description='Tổng hợp và kiểm tra đồ án từ kết quả đã lưu; không huấn luyện mô hình.')
p.add_argument('command',choices=[*STEPS,'all']);args=p.parse_args()
commands=STEPS if args.command=='all' else [args.command]
for command in commands:
    for script in STEPS[command]:subprocess.run([sys.executable,str(ROOT/'src'/f'{script}.py')],cwd=ROOT,check=True)
