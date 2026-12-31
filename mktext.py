"""The passages of common.py as files for llama-output-elim: text/0.txt .. text/5.txt"""
import os; from common import *
os.makedirs("text", exist_ok=True)
for i, d in enumerate(DOCS): open(f"text/{i}.txt", "w").write(passage(d)); print(i, d, len(passage(d)))
