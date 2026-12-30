# Sends one short question to the model to check that the key works.
# Costs a fraction of a cent.
#
# Run from the project root:  .venv/bin/python agent/check_model.py

import sys
import time

sys.path.insert(0, ".")   # so "agent" can be imported when run as a script

from agent import llm

client = llm.connect()
start = time.time()
response = client.chat.completions.create(
    model=llm.MODEL,
    messages=[{"role": "user", "content": "In one short sentence: what is a public transport ridership statistic?"}],
    max_tokens=2000,
)

usage = response.usage
print(f"{llm.MODEL}  {time.time() - start:.1f} s  {usage.prompt_tokens} tokens in, "
      f"{usage.completion_tokens} out  ${llm.cost(response)}")
print(response.choices[0].message.content)
