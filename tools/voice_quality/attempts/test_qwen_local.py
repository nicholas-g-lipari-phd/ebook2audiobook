import json,sys,subprocess,pathlib,wave
p=pathlib.Path.cwd()
root=p/'lib/classes/tts_engines'
models=p/'models/tts/audiocpp'
for b in sys.argv[1:]:
 backend=b.split('-')[0]
 out=p/('run/qwen-test-'+b+'.wav')
 cmd=[sys.executable,'-u',str(root/'workers/audiocpp_worker.py'),'--server',str(root/'venvs/audiocpp/windows-x64-vulkan-acpp/audiocpp_server.exe'),'--model',str(next(models.rglob('qwen3-tts*.gguf'))),'--family','qwen3_tts','--backend',backend,'--clone','--ref-text','required','--ref-fallback','{"x_vector_only_mode":true}']
 if 'noasr' not in b: cmd+=['--asr-model',str(next(models.rglob('qwen3-asr*.gguf')))]
 req=dict(op='tts',voice=str(p/'voices/eng/sf.wav'),language='en',text='This is a local speech synthesis test with a reference voice.',file=str(out))
 if 'fresh' in b:
  tmp=p/'run'/('diag-'+b)
  tmp.mkdir(exist_ok=True)
  w=pathlib.Path(cmd[2])
  cmd[2]=str(tmp/w.name)
  code=w.read_text(encoding='utf8').replace("os.path.join(server_dir, '.e2a_transcripts.json')",repr(str(tmp/'cache.json'))).replace("os.path.join(server_dir, f'.e2a_server_{args.family}.pid')",repr(str(tmp/'server.pid')))
  pathlib.Path(cmd[2]).write_text(code,encoding='utf8')
  (tmp/'worker_helpers.py').write_bytes((w.parent/'worker_helpers.py').read_bytes())
 print(b)
 r=subprocess.run(cmd,input=(json.dumps(req)+'\n')*1,text=True,timeout=300)
 if out.exists():
  with wave.open(str(out)) as f: print(f.getnframes()/f.getframerate())
