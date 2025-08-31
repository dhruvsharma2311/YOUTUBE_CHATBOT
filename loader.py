from youtube_transcript_api import YouTubeTranscriptApi

def get_transcript_from_video( video_id : str):

    # Create an instance
    api = YouTubeTranscriptApi()
    try:
        # Fetch transcript
        transcript = api.fetch(video_id)
    except Exception as e:
        raise RuntimeError(f"Could not fetch transcript for video {video_id}: {e}")

    # If the transcript is not in English, translate it
    if transcript.language_code != "en":
        print("Given text is not in english")

    # Extract text
    text = []
    for snippet in transcript.snippets:
        text.append(snippet.text)

    # Join into a single string
    full_text = " ".join(text)
    return full_text

