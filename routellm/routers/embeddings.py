from functools import lru_cache


@lru_cache(maxsize=1)
def _get_client():
    from openai import OpenAI

    return OpenAI()


def get_embedding(prompt, model):
    response = _get_client().embeddings.create(input=[prompt], model=model)
    return response.data[0].embedding
