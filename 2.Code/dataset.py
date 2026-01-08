import pyttsx3

engine = pyttsx3.init()

text = """
Hello everyone. 
This is a test audio sample for hybrid automatic speech recognition.
We are implementing cross encoder embedding fusion step by step.
"""

engine.save_to_file(text, "sample.wav")
engine.runAndWait()

print("sample.wav generated successfully")
