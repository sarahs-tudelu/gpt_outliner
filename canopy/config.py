from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / '.env')


@dataclass(frozen=True)
class Settings:
    data: Path = Path(os.getenv('CANOPY_DATA_DIR', str(ROOT / 'data')))
    # The take-off: one conversation per document reads the set text-first and cites a source for every value, and the
    # server checks each citation against the PDF (canopy/takeoff.py). It replaced the staged page-worker pipeline, which
    # was removed on 2026-11-10 (on 2026-11-05 the conversation matched it on CFA Fishkill and self-storage at 24-38% of
    # its cost). gpt-6.1-sol since 2026-11-09: on the nine test sets it agreed with Astra on every value both gave, at
    # about a fifth of the cost, but left more values for review. claude-... models also work (canopy/claude.py). Effort
    # high since 2026-12-16: on six test sets it confirmed the same values as xhigh, 20-35% faster.
    takeoff_model: str = os.getenv('CANOPY_TAKEOFF_MODEL', 'gpt-6.1-sol').strip()
    takeoff_effort: str = os.getenv('CANOPY_TAKEOFF_EFFORT', 'high')
    takeoff_rounds: int = max(4, min(80, int(os.getenv('CANOPY_TAKEOFF_ROUNDS', '40'))))
    takeoff_deadline: int = max(300, min(7200, int(os.getenv('CANOPY_TAKEOFF_DEADLINE_SECONDS', '2400'))))
    # Backup reviewer: when the first pass leaves values the server cannot confirm (missing, or failing a check), this
    # model gets only those values with the same tools, and its answers are kept only where they pass the same checks.
    # It never replaces a value the server confirmed. Empty turns the review off. Sol since 2026-12-16: on four test sets it
    # accepted exactly the values Astra did, at about a fifth of the cost.
    takeoff_review_model: str = os.getenv('CANOPY_TAKEOFF_REVIEW_MODEL', 'gpt-6.1-sol').strip()
    takeoff_review_effort: str = os.getenv('CANOPY_TAKEOFF_REVIEW_EFFORT', 'xhigh')
    takeoff_review_rounds: int = max(2, min(40, int(os.getenv('CANOPY_TAKEOFF_REVIEW_ROUNDS', '20'))))
    takeoff_review_deadline: int = max(120, min(3600, int(os.getenv('CANOPY_TAKEOFF_REVIEW_DEADLINE_SECONDS', '1200'))))
    # Builder questions about a drawing (canopy/questions.py): one request with the most relevant sheets.
    question_model: str = os.getenv('CANOPY_QUESTION_MODEL', 'gpt-6-luna').strip()
    question_effort: str = os.getenv('CANOPY_QUESTION_EFFORT', 'high')
    # A Claude take-off or review model runs through Anthropic's API. A declined request is retried server-side on
    # another Claude model; the ledger records which model served each turn.
    claude_fallbacks: bool = os.getenv('CANOPY_CLAUDE_FALLBACKS', '1') != '0'


settings = Settings()


@lru_cache(maxsize=1)
def credentials():
    """Keep secrets in process memory. Never return them through an HTTP endpoint."""
    secret_id = os.getenv('CANOPY_AWS_SECRET_ID')
    if secret_id:
        import boto3
        client = boto3.client('secretsmanager', region_name=os.getenv('AWS_REGION') or None)
        value = client.get_secret_value(SecretId=secret_id)['SecretString']
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        if isinstance(parsed, dict):
            value = next((v for k, v in parsed.items() if k.lower() in
                          ('openai_api_key', 'api_key', 'openai_key', 'key')), None)
        else:
            value = parsed
        if not isinstance(value, str) or not value.strip():
            raise ValueError('AWS secret has no recognized OpenAI API key field')
        return value.strip(), 'AWS Secrets Manager'
    value = os.getenv('OPENAI_API_KEY')
    if not value:
        raise ValueError('Set OPENAI_API_KEY or CANOPY_AWS_SECRET_ID in .env')
    return value, 'Environment'


@lru_cache(maxsize=1)
def anthropic_credentials():
    """The Anthropic key for Claude models: ANTHROPIC_API_KEY, or an anthropic_api_key field in the AWS secret."""
    value = os.getenv('ANTHROPIC_API_KEY')
    if value:
        return value.strip()
    secret_id = os.getenv('CANOPY_AWS_SECRET_ID')
    if secret_id:
        import boto3
        client = boto3.client('secretsmanager', region_name=os.getenv('AWS_REGION') or None)
        try:
            parsed = json.loads(client.get_secret_value(SecretId=secret_id)['SecretString'])
        except json.JSONDecodeError:
            parsed = None
        value = parsed.get('anthropic_api_key') if isinstance(parsed, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError('Claude models need ANTHROPIC_API_KEY, or an anthropic_api_key field in the AWS secret')


def credential_source():
    return 'AWS Secrets Manager' if os.getenv('CANOPY_AWS_SECRET_ID') else (
        'Environment' if os.getenv('OPENAI_API_KEY') else 'Not configured')
