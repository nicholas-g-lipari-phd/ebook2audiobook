"""Local audiobook review controls for the Gradio dashboard."""
from pathlib import Path
from uuid import uuid4
import soundfile as sf
from functools import partial
import gradio as gr
from lib.lang import legends
from tools.voice_quality.qwen import hash_file
from tools.voice_quality.review import record_decision, run_review, save_listening_cases

def discard_take(take):
    if take:
        Path(take['path']).unlink(missing_ok=True)

def panel():
    with gr.Tab(legends['review_title'], elem_id='gr_quality_review', elem_classes='gr-tab') as tab:
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                selected_book = gr.Textbox(label=legends['review_book'], interactive=False, max_lines=1)
                gr.Markdown(legends['review_help'])
                voice = gr.Checkbox(label=legends['review_voice'], value=True)
                wording = gr.Checkbox(label=legends['review_wording'], value=False)
                run = gr.Button(legends['review_run'], variant='secondary')
                status = gr.Textbox(show_label=False, interactive=False, visible=False)
                state = gr.State(None)
            with gr.Column(scale=2, min_width=320, visible=False) as results:
                all_rows = gr.Checkbox(label=legends['review_all'], value=False)
                location = gr.Dropdown(label=legends['review_location'], choices=[], interactive=True)
                details = gr.Textbox(show_label=False, interactive=False, lines=3)
                audio = gr.Audio(label=legends['review_current_take'], interactive=False, type='filepath')
                render = gr.Button(legends['review_render'], variant='secondary', interactive=False)
                take = gr.State(None, delete_callback=discard_take)
                with gr.Group(visible=False) as preview:
                    player = gr.Audio(label=legends['review_new_take'], interactive=False, type='filepath')
                    with gr.Row():
                        save = gr.Button(legends['review_save_take'], variant='primary')
                        discard = gr.Button(legends['review_discard_take'])
                holdout = gr.Checkbox(label=legends['review_holdout'], value=False)
                with gr.Row():
                    accept = gr.Button(legends['review_accepted'])
                    reject = gr.Button(legends['review_rejected'])
                label = gr.Textbox(show_label=False, interactive=False, visible=False)
                with gr.Row():
                    playlist = gr.File(label=legends['review_playlist'], interactive=False)
                    report = gr.File(label=legends['review_report'], interactive=False)
    return tab, run, (selected_book, voice, wording, status, state, results, all_rows, location, details, audio,
        holdout, accept, reject, label, playlist, report, render, take, preview, player, save, discard)

def choices(review, show_all):
    if not review:
        return []
    entries = []
    for index, row in enumerate(review['rows']):
        if not show_all and not row['candidate']:
            continue
        caption = legends['review_position'].format(**row)
        if row['mp3_start']:
            caption += f" ? {row['mp3_part']} ? {row['mp3_start']} ? {row['mp3_end']}"
        if row['reasons']:
            caption += ' ? ' + ', '.join(legends['review_' + key] for key in row['reasons'])
        entries.append((caption, index))
    return entries

def selected_row(review, index, session_id, audiobook):
    if not review or review['session'] != session_id or review['audiobook'] != audiobook:
        raise ValueError('voice_review_changed_files')
    if not isinstance(index, int) or index < 0 or index >= len(review['rows']):
        raise ValueError('review_select')
    row = review['rows'][index]
    if hash_file(Path(row['path'])) != row['sha256']:
        raise ValueError('voice_review_changed_files')
    return row

def summary_text(summary):
    lines = [legends['review_summary'].format(**summary)]
    lines.extend(f"{legends[key]} ? {duration:.1f} s" for key, duration in summary['seconds'].items())
    if summary['skipped_voice'] or summary['skipped_wording']:
        lines.append(legends['review_skipped'].format(**summary))
    evaluation = summary['evaluation']
    if evaluation['accepted'] or evaluation['rejected']:
        lines.append(legends['review_evaluation'].format(**evaluation))
    return '\n'.join(lines)

def connect(controls, session, audiobook, context, ready, take_lock, release_lock, extension, installation,
        open_edit, render_edit, save_edit, export_button):
    tab, run, components = controls
    (selected_book, voice, wording, status, state, results, all_rows, location, details, audio,
        holdout, accept, reject, label, playlist, report, render, take, preview, player, save, discard) = components

    def reset():
        return None, gr.update(visible=False), gr.update(visible=False), False, gr.update(choices=[], value=None), None, None

    def starting():
        return (gr.update(interactive=False), gr.update(visible=True, value=legends['review_starting']),
            gr.update(visible=False), None)

    def review_book(session_id, selected, use_voice, use_wording, progress=gr.Progress()):
        current = context.get_session(session_id)
        if not current or current['status'] not in ready or current.get('audiobook_edit_block_id') is not None:
            return None, gr.update(value=legends['error_editor_unavailable'], visible=True), gr.update(visible=False), None, None
        take_lock(session_id)
        try:
            current['cancellation_requested'] = False
            def advance(index, total, phase):
                if current.get('cancellation_requested') or current['status'] == 'disconnected':
                    raise ValueError('review_cancelled')
                if index % 10 == 0 or index == total - 1:
                    progress((index + 1, total), desc=f'{legends[phase]} ? {index + 1}/{total}')
            review = run_review(current, selected, installation, extension, use_voice, use_wording, advance)
            return review, gr.update(value=summary_text(review['summary']), visible=True), gr.update(visible=True), review['playlist'], review['report']
        except Exception as error:
            message = legends[str(error)] if str(error) in legends else str(error)
            return None, gr.update(value=legends['error_voice_review_failed'].format(error=message), visible=True), gr.update(visible=False), None, None
        finally:
            release_lock(session_id)

    def populate(review, show_all):
        entries = choices(review, show_all)
        return gr.update(choices=entries, value=entries[0][1] if entries else None)

    def clear_take(current_take):
        discard_take(current_take)
        return None, gr.update(visible=False), None

    def listen(review, index, session_id, selected):
        if index is None:
            return None, None, False, gr.update(visible=False), gr.update(interactive=False), gr.update(interactive=False)
        try:
            row = selected_row(review, index, session_id, selected)
        except (ValueError, OSError):
            return legends['voice_review_changed_files'], None, False, gr.update(visible=False), gr.update(interactive=False), gr.update(interactive=False)
        lines = [f"{row['duration']:.2f} s ? {row['text']}"]
        for key, text in zip(('review_heard', 'review_slower', 'review_faster'), row.get('readings', [])):
            lines.append(f'{legends[key]} ? {text}')
        for window in row.get('windows', []):
            if window['score'] < row['window_threshold']:
                lines.append(f"{legends['review_voice']} ? {window['start']:.1f} ? {window['start'] + 2:.1f} s")
        decision = row.get('decision')
        saved = gr.update(value=legends['review_' + decision] if decision else '', visible=bool(decision))
        return '\n'.join(lines), row['path'], row.get('held_out', False), saved, gr.update(interactive=True), gr.update(interactive=True)

    def decide(review, index, session_id, selected, held_out, decision):
        try:
            row = selected_row(review, index, session_id, selected)
            record_decision(Path(review['cache']), row, decision, held_out)
            row.update(decision=decision, held_out=held_out)
            save_listening_cases(Path(review['cache']), review['rows'])
            return review, gr.update(value=legends['review_saved'].format(label=legends['review_' + decision]), visible=True)
        except (ValueError, OSError) as error:
            return review, gr.update(value=legends['error_voice_review_failed'].format(error=str(error)), visible=True)

    def prepare_edit(session_id, selected, row):
        current = context.get_session(session_id)
        if not current or current['status'] not in ready:
            raise ValueError('error_editor_unavailable')
        if current.get('audiobook_edit_block_id') is not None or current.get('audiobook_edit_preview'):
            raise ValueError('review_finish_edit')
        opened = open_edit(session_id, selected, None, row)
        if not opened[1].get('visible'):
            raise ValueError('error_edit_context_lost')
        return current

    def close_edit(current):
        # Release only the transient selection. The editor retains the book and its pending export.
        for key in ('audiobook_edit_block_id', 'audiobook_edit_sentence_idx', 'audiobook_edit_preview', 'audiobook_edit_preview_text'):
            current[key] = None

    def render_take(review, index, session_id, selected, previous):
        path = None
        try:
            discard_take(previous)
            row = selected_row(review, index, session_id, selected)
            path = Path(review['report']).parent / f'take-{uuid4().hex}.{extension}'
            current = prepare_edit(session_id, selected, row)
            try:
                rendered = render_edit(session_id, row['text'], str(path))
                if not rendered[2].get('interactive') or not path.is_file():
                    raise ValueError('review_render_failed')
                info = sf.info(path)
                original = sf.info(row['path'])
                if not info.frames or (info.samplerate, info.channels) != (original.samplerate, original.channels):
                    raise ValueError('review_render_failed')
                new_take = dict(path=str(path), sha256=hash_file(path), source=row['sha256'],
                    text=current['audiobook_edit_preview_text'], index=index, session=session_id, audiobook=selected)
                return new_take, gr.update(visible=True), str(path), gr.update(visible=False)
            finally:
                close_edit(current)
        except (OSError, RuntimeError, ValueError) as error:
            if path:
                path.unlink(missing_ok=True)
            return None, gr.update(visible=False), None, gr.update(visible=True, value=legends[str(error)])

    def save_take(review, index, session_id, selected, pending, show_all):
        try:
            row = selected_row(review, index, session_id, selected)
            if not pending or pending['index'] != index or pending['session'] != session_id or pending['audiobook'] != selected:
                raise ValueError('voice_review_changed_files')
            if pending['source'] != row['sha256'] or hash_file(Path(pending['path'])) != pending['sha256']:
                raise ValueError('voice_review_changed_files')
            current = prepare_edit(session_id, selected, row)
            try:
                current['audiobook_edit_preview'] = pending['path']
                current['audiobook_edit_preview_text'] = pending['text']
                result = save_edit(session_id, pending['text'], review=True)
                if result[1].get('visible') is not False:
                    raise ValueError('review_save_failed')
            finally:
                close_edit(current)
            # Scores and listening labels belong to the old audio. Keep the location
            # available for a second take and leave the other review entries usable.
            current_row = {key:row[key] for key in ('block', 'sentence', 'text', 'path', 'candidate')}
            current_row.update(sha256=pending['sha256'], duration=sf.info(row['path']).duration,
                reasons=['rerendered'], cautions=[], mp3_start='', mp3_end='', export_verification='pending_rebuild')
            review['rows'][index] = current_row
            save_listening_cases(Path(review['cache']), review['rows'])
            return (review, None, gr.update(visible=False), None, row['path'],
                gr.update(value=legends['review_take_saved'], visible=True), result[9], False,
                f"{current_row['duration']:.2f} s ? {row['text']}", gr.update(choices=choices(review, show_all)))
        except (OSError, RuntimeError, ValueError) as error:
            return (review, pending, gr.update(), gr.update(), gr.update(),
                gr.update(visible=True, value=legends[str(error)]), gr.update(), gr.update(), gr.update(), gr.update())

    def book_name(selected):
        return Path(selected).name if selected else legends['review_choose_book']

    for event in (tab.select, audiobook.change):
        event(book_name, inputs=audiobook, outputs=selected_book, queue=False, show_progress='hidden', api_visibility='private')
    for component in (session, audiobook):
        component.change(reset, outputs=[state, status, results, all_rows, location, playlist, report], queue=False, api_visibility='private')
    run.click(starting, outputs=[run, status, results, state], queue=False, show_progress='hidden',
        api_visibility='private').then(
        review_book, inputs=[session, audiobook, voice, wording],
        outputs=[state, status, results, playlist, report], show_progress_on=[status], api_visibility='private').then(
        lambda: gr.update(interactive=True), outputs=run, queue=False, show_progress='hidden', api_visibility='private').then(
        populate, inputs=[state, all_rows], outputs=location, api_visibility='private')
    all_rows.change(populate, inputs=[state, all_rows], outputs=location, api_visibility='private')
    location.change(listen, inputs=[state, location, session, audiobook],
        outputs=[details, audio, holdout, label, accept, reject], api_visibility='private')
    for event in (session.change, audiobook.change, location.change, run.click, discard.click):
        event(clear_take, inputs=take, outputs=[take, preview, player], queue=False, show_progress='hidden', api_visibility='private')
    location.change(lambda index: gr.update(interactive=index is not None), inputs=location, outputs=render,
        queue=False, show_progress='hidden', api_visibility='private')
    inputs = [state, location, session, audiobook, take]
    render.click(render_take, inputs=inputs, outputs=[take, preview, player, label], show_progress_on=[render],
        api_visibility='private')
    save.click(save_take, inputs=[*inputs, all_rows],
        outputs=[state, take, preview, player, audio, label, export_button, holdout, details, location],
        show_progress_on=[save], api_visibility='private')
    for button, decision in ((accept, 'accepted'), (reject, 'rejected')):
        button.click(partial(decide, decision=decision),
            inputs=[state, location, session, audiobook, holdout], outputs=[state, label], api_visibility='private')
