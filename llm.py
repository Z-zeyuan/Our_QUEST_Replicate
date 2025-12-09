import openai
import os
import random
from datetime import datetime
import time

# Function to initialize the OpenAI API
def init_chatgpt(api_key):
    openai.api_key = api_key
    
# Function to split text into smaller chunks
def split_text(text, max_chunk_size=15900):
    chunks = []
    while len(text) > max_chunk_size:
        idx = text.rfind(' ', 0, max_chunk_size)
        if idx == -1:
            idx = max_chunk_size
        chunks.append(text[:idx])
        text = text[idx:]
    chunks.append(text)
    return chunks

from openai.error import APIError, RateLimitError, ServiceUnavailableError, Timeout

def ask_completion_with_retry(messages, model, max_tokens=1000, n=1, stop=None, temperature=0, retries=3, delay=5):
    attempt = 0
    while attempt < retries:
        try:
            response = openai.ChatCompletion.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                n=n,
                stop=stop,
                temperature=temperature
            )
            # 返回响应结果
            usage = response['usage']
            tokens = usage.get('total_tokens', 0)
            return response.choices[0].message['content'].strip() , tokens
        except (APIError, RateLimitError, ServiceUnavailableError, Timeout) as e:
            print(f"Request failed: {e}. Retrying in {delay} seconds...")
            attempt += 1
            time.sleep(delay)
    raise Exception(f"Failed after {retries} retries.")
