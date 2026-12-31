# Sends one short question to the model to check that the key works.
# Costs a fraction of a cent.
#
# Run from the project root:  .venv/bin/python agent/check_model.py

import sys
import time

sys.path.insert(0, ".")   # so "agent" can be imported when run as a script

from agent import llm

model = llm.connect()
start = time.time()
reply = model.invoke("In one short sentence: what is a public transport ridership statistic?")

usage = reply.usage_metadata or {}
print(f"{llm.MODEL}  {time.time() - start:.1f} s  {usage.get('input_tokens')} tokens in, "
      f"{usage.get('output_tokens')} out  ${llm.cost(reply)}")
print(reply.text)
