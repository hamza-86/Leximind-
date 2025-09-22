# summarizer.py

# This file contains the logic for text summarization.
# It uses a pre-trained model from the Hugging Face Transformers library.

from transformers import pipeline

# We initialize the summarization pipeline once when the module is loaded.
# This makes the process much faster on subsequent calls.
# The 'sshleifer/distilbart-cnn-12-6' model is a good choice
# because it is small and fast.
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def get_summary(text):
    """
    Generates a concise summary of the input text.
    
    Args:
        text (str): The full text of the legal judgment to be summarized.
        
    Returns:
        str: A summary of the input text.
    """
    if not text:
        return None
    
    # The summarizer model has a maximum input length, so we'll truncate it
    # to the first 1000 characters to avoid errors on very long documents.
    # We will also add some padding for the summary length.
    try:
        summary = summarizer(text[:1000], max_length=150, min_length=50, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        print(f"Error during summarization: {e}")
        return "Could not generate a summary for this document."

# The if __name__ == "__main__" block is for testing purposes only.
if __name__ == "__main__":
    test_text = """
    In a landmark judgment today, the Supreme Court of India ruled on a complex case 
    involving motor vehicle insurance claims. The case, which was filed under the 
    Motor Accidents Claims Tribunal, addressed the issue of negligence in a head-on collision. 
    The court's decision clarified the liability of insurance companies in instances 
    of driver negligence, stating that the company cannot escape its duty to provide 
    compensation if the policy is valid. This judgment is expected to set a new precedent 
    for similar cases across the country, ensuring that victims of road accidents 
    receive timely and fair compensation, even if the driver is found to be at fault.
    """
    print(get_summary(test_text))
