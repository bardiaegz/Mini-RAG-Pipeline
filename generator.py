from transformers import pipeline

class AnswerGenerator:
    def __init__(self,
                 model_name: str,
                 system_prompt: str,
                 max_new_tokens: int = 100):
        print('Loading generation model...')
        self.pipe = pipeline('text-generation',
                             model=model_name)
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        print('Generation model ready.')

    def generate(self,
                 query: str,
                 context: str) -> str:
        messages = [
            {
                'role': 'system',
                'content': self.system_prompt
            },
            {
                'role': 'user',
                'content': f'Context: {context}\n\nQuestion: {query}'
            }
        ]

        result = self.pipe(messages,
                           max_new_tokens=self.max_new_tokens,
                           do_sample=False)
        
        return result[0]['generated_text'][-1]['content']