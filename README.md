# ATC - Automatic Transcription and save it to database

## Steps To install and run 

1. `py -3.12 -m venv asr`
2. `asr\Scripts\activate` or `.\asr\Scripts\activate`
3. `pip install --no-index --find-links=deps\ -r requirements.lock`  for offline installation to store the dependencies in deps folder follow the instructions in the miscellaneous commands section 

Use  `pip install -r requirements.lock` for online installation
4. Create a Database named `Testing` in postgres sql 
with user `postgres` and password `admin`.
Make sure you have downloaded the postgres sql and it is running.
4. python appy.py 
5. On your browser open `http://127.0.0.1:6400`


### Miscellaneous commands
For getting the wheel files follow the instructions below
    `pip freeze > requirements.lock`
    and then save them in **deps** folder using `pip wheel -r requirements.lock -w deps\`

### Cut a mp3 file from some time duration
ffmpeg -i sample3.mp3 -ss 00:06:58 -t 00:00:22 -c copy sample4.mp3