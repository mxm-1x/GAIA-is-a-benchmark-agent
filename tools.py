import re
import requests
from smolagents import tool
from huggingface_hub import HfApi
from markdownify import markdownify

@tool
def get_hf_model_metadata(model_id: str) -> str:
    """
    Fetches live download metrics and primary tags for a specific model on the Hugging Face Hub.
    
    Args:
        model_id: The identifier of the model (e.g., 'openai-community/gpt2').
    """
    try:
        hub_api = HfApi()
        summary = hub_api.model_info(model_id)
        tag_list = ", ".join(summary.tags[:3])
        return (
            f"The model {model_id} currently has {summary.downloads} downloads. "
            f"Primary tags associated: {tag_list}."
        )
    except Exception as error:
        return f"Failed to retrieve model data: {str(error)}"

@tool
def scrape_page_as_markdown(target_url: str) -> str:
    """
    Accessed a specified URL and converts its HTML content into clean markdown.
    
    Args:
        target_url: Valid web address to scrape.
    """
    try:
        web_response = requests.get(target_url, timeout=20)
        web_response.raise_for_status()
        
        # Transform HTML to Markdown and trim
        raw_md = markdownify(web_response.text).strip()
        
        # Normalize whitespace issues
        polished_md = re.sub(r"\n{3,}", "\n\n", raw_md)
        return polished_md
    except Exception as error:
        return f"Access error at {target_url}: {str(error)}"