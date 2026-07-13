from utils.transcript import get_transcript

url = input("Enter YouTube URL: ")

text = get_transcript(url)

print(text[:1000])