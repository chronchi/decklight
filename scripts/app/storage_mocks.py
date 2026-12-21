"""Storage mocks for the storage plan revision 7 (docs/plans/2026-12-11-storage.md): Settings > Storage,
Saved games in Select mode, permanent-delete preview, size-limit sheet, cleanup report, busy art and the
refusal from a second app copy, restored settings, startup recovery, interrupted deletion, found LAN games,
Empty Trash preview, explicit rebuild, an expired preview and a journal detail. Static HTML using the app's
real CSS (web/styles.css, features/games/games.css, features/ask/ask.css) at phone size 412x915, en and
pt-BR. Night palette only; text contrast is measured from the rendered page and printed (WCAG 2.2 AA,
>= 4.5:1); the same pages are re-rendered at 360 px to catch clipped text.

Screens (14 x 2 locales): storage, storage-games, storage-confirm, storage-cap, storage-report,
storage-busy, storage-restored, storage-recovered, storage-interrupted, storage-lan-found,
storage-trash, storage-rebuild, storage-expired, storage-journal.
Numbers agree across screens: 612 saved games use 245 MB (an online Bo3 is about 0.4 MB), their match logs
78 MB, so the game-plus-log budget is 323 MB against a 300 MB limit (over by 23 MB). Six full logs
(7.6 MB) are excluded from the cap; 3 logs (3.8 MB) are protected by stars or a live session. A journal is
1.26 MB full, 0.6 MB slim. Trash holds 5 legacy files (2.0 MB): 4 eligible (1.6 MB) and 1 kept (0.4 MB).
Consequence lines follow the preview size: the plan's singular strings for one game, the plural forms ("these
games' messages") for a preview of several games. The confirm preview covers 23 games.

Run: uv run --no-project python scripts/app/storage_mocks.py [web] [out]
(If Playwright is absent the script re-runs itself with --with playwright==1.57.0, using the cache.)"""
import glob, http.server, os, sys, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
web = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/ui/mocks/storage"
out.mkdir(parents=True, exist_ok=True)

try:
    from playwright.sync_api import sync_playwright
except ModuleNotFoundError:
    # The acceptance command has no --with: re-run this same script inside uv with Playwright.
    if os.environ.get("STORAGE_MOCKS_BOOTSTRAPPED"):
        raise
    env = dict(os.environ, STORAGE_MOCKS_BOOTSTRAPPED="1")
    os.execvpe("uv", ["uv", "run", "--no-project", "--with", "playwright==1.57.0",
                      "python", *sys.argv], env)


def launch(p):
    """Playwright's own browser build if it is installed; otherwise the newest cached Chromium. The laptop's
    cache has the browser for playwright 1.57 (no downloads, nothing written outside the repo)."""
    try:
        if Path(p.chromium.executable_path).exists():
            return p.chromium.launch()
    except Exception:
        pass
    pats = ["~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell",
            "~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome"]
    for pat in pats:
        found = sorted(glob.glob(os.path.expanduser(pat)), reverse=True)
        if found:
            return p.chromium.launch(executable_path=found[0])
    return p.chromium.launch()


BACK = ('<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5"/></svg>')
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M8 5l5 5-5 5"/></svg>'
TICK = '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 12.5 4 4 8-9"/></svg>'
STAR = ('<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.6-5 2.6'
        '.9-5.6-4-3.9 5.6-.8z"/></svg>')
INFO = ('<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/>'
        '<path d="M12 11.2v5M12 8.2v.4"/></svg>')

S = {
    "en": dict(
        title="Storage", back="Back", back_aria="Back to Settings",
        used="Used on this device", total="1,219 MB",
        total_sub="Saved games, match logs, art, models, analyses and Trash",
        bykind="By kind",
        games="Saved games", games_sz="245 MB", games_n="612 games",
        games_why="Games, turns and reviews. Starred and live games stay.",
        logs="Online match logs", logs_sz="78 MB", logs_n="940 logs",
        logs_why="Slim logs for your games. Saved games keep working.",
        logs_note="3 logs (3.8 MB) kept because their games are starred or live",
        logs_full="6 full logs (7.6 MB) kept. Review their retention reasons in Online match logs",
        art="Card art", art_sz="612 MB", art_n="8,412 of 14,792 images",
        art_why="Deleted images download again when you open a card.",
        models="Models", models_sz="264 MB", models_n="3 models",
        models_why="The bot downloads them again when needed.",
        analysis="Analysis", analysis_sz="18 MB", analysis_n="37 review files",
        analysis_why="Old reviews; delete them by preview.",
        trash="Trash (legacy)", trash_sz="2.0 MB", trash_n="5 legacy files",
        trash_why="Legacy only; Empty Trash has its own preview.",
        limit="Size limit", cap_v="300 MB",
        cap_hint="When the limit is exceeded, Decklight removes the oldest unstarred games after an ordinary "
                 "match save. The same match-log effects apply",
        over_t="Over your limit by 23 MB",
        over_b="Saved games and their match logs use 323 MB of 300 MB. Cleanup waits until the next ordinary "
              "match save.",
        review_limit="Review size limit",
        rebuild="Rebuild records from match logs",
        rebuild_hint="Preview missing games that full logs can rebuild.",
        games_title="Saved games", select="Select", select_hint="Long press a game to select.",
        filter_all="All", filter_hosted="Hosted", filter_bot="Bot", filter_people="People",
        sel="23 selected", sel_size="9.2 MB", all="All 612", review_del="Review deletion",
        kept="Kept", hosted_badge="HOSTED",
        confirm_t="Delete 23 games permanently?", confirm_sub="23 games (9.2 MB) reviewed.",
        c_slim="This game's messages will no longer be available in its match log",
        c_slim_pl="These games' messages will no longer be available in their match logs",
        c_slim_n="21 slim match logs lose these messages",
        c_full="The full match log keeps this game's messages",
        c_full_pl="The full match logs keep these games' messages",
        c_full_n="2 games are linked from full logs",
        c_last="Deleting the last saved game also removes its slim match log",
        c_last_pl="Deleting the last saved game of a match also removes its slim match log",
        c_last_n="6 logs have no other saved game",
        c_prot="12 games (4.8 MB) kept because they are starred or live",
        c_warn="Permanent. This cannot be undone.", cancel="Cancel", delete="Delete permanently",
        cap_title="Saved games and online match logs limit",
        cap_sub="Saved games and their match logs · 323 MB used",
        cap_off="Off", cap_300="300 MB", cap_500="500 MB", cap_1="1 GB", cap_custom="Custom…", cap_ph="MB",
        cap_note="When the limit is exceeded, Decklight removes the oldest unstarred games after an ordinary "
                 "match save. The same match-log effects apply",
        cap_prev_t="Over your limit by 23 MB",
        cap_prev_b="60 oldest unstarred games (24 MB) will be removed now.",
        cap_prev_keep="2 logs (2.5 MB) kept because their games are starred or live",
        cap_prev_full="6 full logs (7.6 MB) kept. Review their retention reasons in Online match logs",
        cap_apply="Apply limit",
        report_t="Saved games",
        rep_t="Removed 4 oldest games (1.6 MB)",
        rep_b="1.6 MB reclaimed. The oldest unstarred games were removed after a match save.",
        rep_1="2 logs (2.5 MB) kept. Match did not finish cleanly.",
        rep_2="1 log (1.3 MB) kept. Verification failed.",
        rep_3="1 log (1.3 MB) kept. Kept full: reason not recorded.",
        rep_skip_t="Skipped 1 game: Labrynth vs Tenpai",
        rep_skip_b="The match log changed. Review deletion again.",
        rep_show="Show games", rep_change="Change limit",
        busy_t="Art and models are managed by another running copy of the app. Close it and try again.",
        busy_b="Deletion, downloads and art fetches are paused in this copy.",
        busy="Busy", busy_art="A download is running.", busy_models="Managed by the other copy.",
        restored="Storage settings were restored from a backup; recent stars or limit changes may be missing. "
                 "Review the size limit to turn it back on.",
        restored_b="The limit stays off until you confirm a new preview.",
        restored_btn="Review limit", paused="Paused",
        paused_hint="The limit resumes after you confirm a new preview.",
        rec_t="Recovered 2 games from match logs",
        rec_b="Rebuilt from full logs at startup. Both records now open normally.",
        rec_sec="Recovered", rec_btn="Review saved games",
        int_t="A deletion was interrupted and may not have finished. Review your saved games.",
        int_b="Surviving files were kept. Nothing was resumed.",
        int_btn="Review saved games",
        lan_t="3 LAN games found that are not in your list",
        lan_b="1.2 MB in rooms/ stays outside Games until you restore it.",
        lan_meta="In rooms/ · Bo3 · 0.4 MB",
        lan_sel="2 selected (0.8 MB)", lan_restore="Restore 2 (0.8 MB)", lan_delete="Delete 1 (0.4 MB)",
        lan_over="Over your limit by 24 MB after restore. Cleanup waits until the next ordinary match save.",
        trash_t="Empty Trash",
        trash_b="2.0 MB in Trash. 4 files (1.6 MB) can be removed. 1 file (0.4 MB) stays.",
        trash_elig="Eligible", trash_kept="Kept",
        trash_keep_why="Kept: an unsettled match log still expects this game",
        trash_log_note="1 match log (1.3 MB) kept because it holds the evidence protecting 1 Trash file.",
        trash_btn="Empty Trash permanently",
        rb_title="Rebuild records", rb_t="This can bring back games you deleted",
        rb_b="2 games (0.8 MB) from 2 full logs (2.5 MB).",
        rb_note="Over your limit by 24 MB after rebuild. Cleanup waits until the next ordinary match save.",
        rb_cancel="Cancel", rb_btn="Rebuild 2 games",
        exp_t="This preview expired. Review again.",
        exp_b="Nothing was deleted. The game list may have changed.",
        exp_close="Close", exp_again="Review again",
        j_title="Match log", j_session="Session 2026-12-09 21:14",
        j_meta="Slim match log · clean",
        j_linked="Linked games", j_duel="Duel", j_open="Open", j_missing="Saved game file is missing",
        j_facts="Session", j_format="Format", j_started="Started", j_ended="Ended", j_duels="Duels",
        j_log="Log", j_format_v="Bo3", j_started_v="21:14", j_ended_v="22:06",
        j_duels_v="3 started · 2 linked", j_log_v="0.6 MB of 1.26 MB",
        j_orphan="Match log without saved games",
        j_orphan_b="This slim log has no linked games left. Remove it by preview.",
        j_remove="Remove match log",
    ),
    "pt-BR": dict(
        title="Armazenamento", back="Voltar", back_aria="Voltar para Ajustes",
        used="Usado neste aparelho", total="1.219 MB",
        total_sub="Jogos, registros, arte, modelos, análises e lixeira",
        bykind="Por tipo",
        games="Jogos salvos", games_sz="245 MB", games_n="612 jogos",
        games_why="Jogos, turnos e revisões. Jogos com estrela ou em andamento ficam.",
        logs="Registros de partidas online", logs_sz="78 MB", logs_n="940 registros",
        logs_why="Registros enxutos dos seus jogos. Os jogos salvos continuam funcionando.",
        logs_note="3 registros (3,8 MB) mantidos por estrela ou sessão em andamento",
        logs_full="6 completos (7,6 MB) mantidos. Veja os motivos em Registros de partidas online",
        art="Arte das cartas", art_sz="612 MB", art_n="8.412 de 14.792 imagens",
        art_why="As imagens apagadas baixam de novo quando você abre uma carta.",
        models="Modelos", models_sz="264 MB", models_n="3 modelos",
        models_why="O bot baixa de novo quando precisar.",
        analysis="Análises", analysis_sz="18 MB", analysis_n="37 arquivos de revisão",
        analysis_why="Revisões antigas; exclua por prévia.",
        trash="Lixeira (legada)", trash_sz="2,0 MB", trash_n="5 arquivos legados",
        trash_why="Só arquivos legados; Esvaziar lixeira tem prévia própria.",
        limit="Limite de tamanho", cap_v="300 MB",
        cap_hint="Quando o limite é ultrapassado, o Decklight remove os jogos mais antigos sem estrela depois "
                 "de uma partida salva comum. Os mesmos efeitos nos registros de partida se aplicam",
        over_t="Acima do seu limite em 23 MB",
        over_b="Jogos salvos e os registros deles usam 323 MB de 300 MB. A limpeza espera a próxima partida "
              "salva comum.",
        review_limit="Revisar limite",
        rebuild="Recriar registros a partir dos registros de partidas",
        rebuild_hint="Veja jogos que faltam e podem ser recriados.",
        games_title="Jogos salvos", select="Selecionar", select_hint="Toque e segure um jogo para selecionar.",
        filter_all="Todos", filter_hosted="Anfitrião", filter_bot="Bot", filter_people="Pessoas",
        sel="23 selecionados", sel_size="9,2 MB", all="Todos os 612", review_del="Revisar exclusão",
        kept="Mantido", hosted_badge="ANFITRIÃ",
        confirm_t="Excluir 23 jogos permanentemente?", confirm_sub="23 jogos (9,2 MB) revisados.",
        c_slim="As mensagens deste jogo não estarão mais disponíveis no registro de partida dele",
        c_slim_pl="As mensagens destes jogos não estarão mais disponíveis nos registros de partida deles",
        c_slim_n="21 registros enxutos perdem essas mensagens",
        c_full="O registro de partida completo mantém as mensagens deste jogo",
        c_full_pl="Os registros de partida completos mantêm as mensagens destes jogos",
        c_full_n="2 jogos estão vinculados a registros completos",
        c_last="Excluir o último jogo salvo também remove o registro de partida enxuto dele",
        c_last_pl="Excluir o último jogo salvo de uma partida também remove o registro de partida enxuto dela",
        c_last_n="6 registros não têm outro jogo salvo",
        c_prot="12 jogos (4,8 MB) ficam porque estão com estrela ou em andamento",
        c_warn="Permanente. Isso não pode ser desfeito.", cancel="Cancelar", delete="Excluir permanentemente",
        cap_title="Limite de jogos salvos e registros de partidas online",
        cap_sub="Jogos salvos e os registros deles · 323 MB usados",
        cap_off="Desligado", cap_300="300 MB", cap_500="500 MB", cap_1="1 GB", cap_custom="Personalizado…",
        cap_ph="MB",
        cap_note="Quando o limite é ultrapassado, o Decklight remove os jogos mais antigos sem estrela depois "
                 "de uma partida salva comum. Os mesmos efeitos nos registros de partida se aplicam",
        cap_prev_t="Acima do seu limite em 23 MB",
        cap_prev_b="60 jogos mais antigos sem estrela (24 MB) serão removidos agora.",
        cap_prev_keep="2 registros (2,5 MB) mantidos porque os jogos estão com estrela ou em andamento",
        cap_prev_full="6 registros completos (7,6 MB) mantidos. Veja os motivos em Registros de partidas online",
        cap_apply="Aplicar limite",
        report_t="Jogos salvos",
        rep_t="Removemos os 4 jogos mais antigos (1,6 MB)",
        rep_b="1,6 MB liberados. Os jogos mais antigos sem estrela foram removidos depois de uma partida salva.",
        rep_1="2 registros (2,5 MB) mantidos. A partida não terminou de forma limpa.",
        rep_2="1 registro (1,3 MB) mantido. A verificação falhou.",
        rep_3="1 registro (1,3 MB) mantido. Mantido completo: motivo não registrado.",
        rep_skip_t="1 jogo ignorado: Labrynth vs Tenpai",
        rep_skip_b="O registro de partida mudou. Revise a exclusão de novo.",
        rep_show="Ver jogos", rep_change="Mudar limite",
        busy_t="A arte e os modelos são gerenciados por outra cópia do app em execução. Feche-a e tente de novo.",
        busy_b="Exclusão, downloads e busca de arte ficam pausados nesta cópia.",
        busy="Ocupado", busy_art="Um download está em andamento.", busy_models="Gerenciado pela outra cópia.",
        restored="As configurações de armazenamento foram restauradas de um backup; estrelas ou limites "
                 "recentes podem faltar. Revise o limite de tamanho para ativá-lo de novo.",
        restored_b="O limite só volta com uma nova prévia confirmada.",
        restored_btn="Revisar limite", paused="Pausado",
        paused_hint="O limite volta depois que você confirmar uma nova prévia.",
        rec_t="Recuperamos 2 jogos a partir dos registros de partidas",
        rec_b="Recriados a partir de registros completos na inicialização. Os dois registros abrem normalmente.",
        rec_sec="Recuperados", rec_btn="Revisar jogos salvos",
        int_t="Uma exclusão foi interrompida e pode não ter terminado. Revise seus jogos salvos.",
        int_b="Os arquivos restantes foram mantidos. Nada foi retomado.",
        int_btn="Revisar jogos salvos",
        lan_t="3 jogos de LAN encontrados que não estão na sua lista",
        lan_b="1,2 MB em rooms/ ficam fora dos jogos até você restaurar.",
        lan_meta="Em rooms/ · MD3 · 0,4 MB",
        lan_sel="2 selecionados (0,8 MB)", lan_restore="Restaurar 2 (0,8 MB)", lan_delete="Excluir 1 (0,4 MB)",
        lan_over="Acima do seu limite em 24 MB depois de restaurar. A limpeza espera a próxima partida salva comum.",
        trash_t="Esvaziar lixeira",
        trash_b="2,0 MB na lixeira. 4 arquivos (1,6 MB) podem ser removidos. 1 arquivo (0,4 MB) fica.",
        trash_elig="Elegíveis", trash_kept="Mantidos",
        trash_keep_why="Mantido: um registro de partida não resolvido ainda espera este jogo",
        trash_log_note="1 registro de partida (1,3 MB) mantido porque guarda a evidência que protege 1 arquivo "
                       "da lixeira.",
        trash_btn="Esvaziar a lixeira permanentemente",
        rb_title="Recriar registros", rb_t="Isso pode trazer de volta jogos que você excluiu",
        rb_b="2 jogos (0,8 MB) a partir de 2 registros completos (2,5 MB).",
        rb_note="Acima do seu limite em 24 MB depois de recriar. A limpeza espera a próxima partida salva comum.",
        rb_cancel="Cancelar", rb_btn="Recriar 2 jogos",
        exp_t="Esta prévia expirou. Revise de novo.",
        exp_b="Nada foi excluído. A lista de jogos pode ter mudado.",
        exp_close="Fechar", exp_again="Revisar de novo",
        j_title="Registro de partida", j_session="Sessão 2026-12-09 21:14",
        j_meta="Registro enxuto · limpo",
        j_linked="Jogos vinculados", j_duel="Duelo", j_open="Abrir",
        j_missing="O arquivo do jogo salvo está faltando",
        j_facts="Sessão", j_format="Formato", j_started="Início", j_ended="Fim", j_duels="Duelos",
        j_log="Registro", j_format_v="MD3", j_started_v="21:14", j_ended_v="22:06",
        j_duels_v="3 iniciados · 2 vinculados", j_log_v="0,6 MB de 1,26 MB",
        j_orphan="Registro de partida sem jogos salvos",
        j_orphan_b="Este registro enxuto não tem mais jogos vinculados. Remova por prévia.",
        j_remove="Remover registro de partida",
    ),
}

# Badge, style, decks, meta, starred, selected, hosted.
GAMES = {
    "en": [("WON", "w", "Blue-Eyes vs Branded", "Today · Bo3 · 0.4 MB", False, True, False),
           ("LOST", "l", "Snake-Eye vs Kashtira", "Today · Bo3 · 0.5 MB", True, False, False),
           ("HOSTED", "s", "Blue-Eyes vs Snake-Eye", "Today · Bo3 · 0.4 MB", False, True, True),
           ("WON", "w", "Labrynth vs Tenpai", "9 Dec · Bo3 · 0.4 MB", False, True, False),
           ("WON", "w", "Branded vs Exosister", "9 Dec · Bo1 · 0.3 MB", True, False, False),
           ("LOST", "l", "Swordsoul vs Mathmech", "8 Dec · Bo3 · 0.4 MB", False, True, False),
           ("WON", "w", "Purrely vs Rescue-ACE", "8 Dec · Bo3 · 0.5 MB", False, True, False),
           ("LOST", "l", "Yummy vs Floowandereeze", "7 Dec · Bo3 · 0.4 MB", True, False, False),
           ("WON", "w", "Mathmech vs Spright", "6 Dec · Bo3 · 0.5 MB", False, False, False)],
    "pt-BR": [("GANHOU", "w", "Blue-Eyes vs Branded", "Hoje · MD3 · 0,4 MB", False, True, False),
              ("PERDEU", "l", "Snake-Eye vs Kashtira", "Hoje · MD3 · 0,5 MB", True, False, False),
              ("ANFITRIÃ", "s", "Blue-Eyes vs Snake-Eye", "Hoje · MD3 · 0,4 MB", False, True, True),
              ("GANHOU", "w", "Labrynth vs Tenpai", "9 dez · MD3 · 0,4 MB", False, True, False),
              ("GANHOU", "w", "Branded vs Exosister", "9 dez · MD1 · 0,3 MB", True, False, False),
              ("PERDEU", "l", "Swordsoul vs Mathmech", "8 dez · MD3 · 0,4 MB", False, True, False),
              ("GANHOU", "w", "Purrely vs Rescue-ACE", "8 dez · MD3 · 0,5 MB", False, True, False),
              ("PERDEU", "l", "Yummy vs Floowandereeze", "7 dez · MD3 · 0,4 MB", True, False, False),
              ("GANHOU", "w", "Mathmech vs Spright", "6 dez · MD3 · 0,5 MB", False, False, False)],
}

RECOVERED = {"en": [("Blue-Eyes vs Branded", "9 Dec · Bo3 · 0.4 MB", "Record 8f3a…c21"),
                    ("Purrely vs Rescue-ACE", "8 Dec · Bo3 · 0.5 MB", "Record 41d9…a07")],
             "pt-BR": [("Blue-Eyes vs Branded", "9 dez · MD3 · 0,4 MB", "Registro 8f3a…c21"),
                       ("Purrely vs Rescue-ACE", "8 dez · MD3 · 0,5 MB", "Registro 41d9…a07")]}

LAN = {"en": [("Blue-Eyes vs Branded", True), ("Labrynth vs Tenpai", True), ("Swordsoul vs Mathmech", False)],
       "pt-BR": [("Blue-Eyes vs Branded", True), ("Labrynth vs Tenpai", True), ("Swordsoul vs Mathmech", False)]}

TRASH = {"en": [("Blue-Eyes vs Branded", "9 Dec · 0.4 MB"), ("Labrynth vs Tenpai", "8 Dec · 0.4 MB"),
                ("Swordsoul vs Mathmech", "7 Dec · 0.4 MB"), ("Tearlaments vs Kashtira", "6 Dec · 0.4 MB")],
         "pt-BR": [("Blue-Eyes vs Branded", "9 dez · 0,4 MB"), ("Labrynth vs Tenpai", "8 dez · 0,4 MB"),
                   ("Swordsoul vs Mathmech", "7 dez · 0,4 MB"), ("Tearlaments vs Kashtira", "6 dez · 0,4 MB")]}

REBUILD = {"en": [("Blue-Eyes vs Branded", "9 Dec · Bo3 · 0.4 MB"), ("Purrely vs Rescue-ACE", "8 Dec · Bo3 · 0.4 MB")],
           "pt-BR": [("Blue-Eyes vs Branded", "9 dez · MD3 · 0,4 MB"), ("Purrely vs Rescue-ACE", "8 dez · MD3 · 0,4 MB")]}

CSS = """
#settings .st-body { padding-top: 6px; }
#settings .st-body section { margin-top: 12px; }
#settings .st-total { margin-top: 2px; padding: 12px 14px; border-radius: 14px; border: 1px solid var(--line-2);
  background: linear-gradient(180deg, var(--accent-tint), transparent 78%), var(--raise); }
#settings .st-used { font-size: 32px; font-weight: 300; line-height: 1.1; color: var(--text);
  font-variant-numeric: tabular-nums; }
#settings .st-usedl { margin-top: 3px; font-size: 12.5px; color: var(--muted); line-height: 1.4; }
#settings .stlist { display: grid; gap: 6px; }
#settings .stkind { display: grid; grid-template-columns: 1fr auto auto; gap: 1px 8px; align-items: center;
  width: 100%; min-height: 44px; padding: 6px 12px; text-align: left; border-radius: 12px;
  border: 1px solid var(--line-2); background: var(--raise); }
#settings .stkind .nm { grid-column: 1; font-size: 14.5px; color: var(--text); }
#settings .stkind .sz { grid-column: 2; font-size: 13.5px; color: var(--text); font-variant-numeric: tabular-nums; }
#settings .stkind .ct { grid-column: 1; font-size: 11.5px; color: var(--muted); }
#settings .stkind .busyflag { grid-column: 1; font-size: 12px; color: var(--accent); }
#settings .stkind .go { grid-column: 3; grid-row: 1 / 3; align-self: center; }
#settings .stkind .why { grid-column: 1 / -1; margin-top: 3px; font-size: 11.5px; color: var(--muted);
  line-height: 1.35; }
#settings .stkind .kep { grid-column: 1 / 3; font-size: 11.5px; color: var(--muted); line-height: 1.35; }
#settings .stkind.hasnotes .go { grid-row: 1 / span 4; }
#settings .stkind[aria-disabled="true"] { cursor: default; }
#settings .stkind[aria-disabled="true"] .go { opacity: 0.35; }
#settings .stkind .chev { width: 16px; height: 16px; }
#settings .st-hint { margin: 5px 2px 0; font-size: 12px; color: var(--muted); line-height: 1.45; }
#settings .st-action { display: grid; grid-template-columns: minmax(0, 1fr) 16px; gap: 1px 8px;
  align-items: center; width: 100%; min-height: 54px; padding: 7px 12px; text-align: left;
  border-radius: 12px; border: 1px solid rgba(var(--accent-rgb), 0.4); background: var(--accent-tint); }
#settings .st-action .at { grid-column: 1; font-size: 14px; color: var(--text); }
#settings .st-action .ah { grid-column: 1; font-size: 11.5px; color: var(--muted); line-height: 1.35; }
#settings .st-action .chev { grid-column: 2; grid-row: 1 / 3; }
#settings .st-notice { margin: 8px 0 2px; padding: 11px 13px; border-radius: 12px;
  border: 1px solid rgba(var(--accent-rgb), 0.38);
  background: linear-gradient(180deg, var(--accent-tint), transparent 82%), var(--raise); }
#settings .st-notice.warn { border-color: rgba(var(--danger-rgb), 0.5);
  background: linear-gradient(180deg, rgba(var(--danger-rgb), 0.08), transparent 82%), var(--raise); }
#settings .st-rh { display: flex; align-items: flex-start; gap: 10px; }
#settings .st-rh svg { width: 20px; height: 20px; flex: none; margin-top: 1px; color: var(--accent);
  fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
#settings .st-notice.warn .st-rh svg { color: var(--danger); }
#settings .st-rt { font-size: 14px; color: var(--text); line-height: 1.4; }
#settings .st-rp { margin: 4px 0 0 30px; font-size: 12.5px; color: var(--muted); line-height: 1.4; }
#settings .st-racts { display: flex; gap: 8px; margin: 10px 0 0 30px; }
#settings .st-racts .ak-btn { min-height: 36px; font-size: 13px; padding: 0 12px; }
#settings .st-rlines { margin: 5px 0 0 30px; display: grid; gap: 2px; font-size: 12.5px; color: var(--text);
  line-height: 1.4; }
#settings .st-rlines .sk { color: var(--muted); }

#settings .st-tools { display: flex; align-items: center; gap: 8px; margin-top: 4px; }
#settings .st-tools .gm-chips { flex: 1; margin: 0; }
#settings .st-tools .gm-chips button { min-height: 34px; font-size: 12.5px; padding: 0 10px; }
#settings .st-select { min-height: 34px; flex: none; font-size: 12.5px; padding: 0 12px; }
#settings .st-presshint { margin: 3px 2px 0; font-size: 12px; color: var(--muted); }
#settings .st-selbar { display: flex; align-items: center; gap: 8px; min-height: 50px; padding: 2px 0;
  border-bottom: 1px solid var(--line); margin-top: 2px; }
#settings .st-selt { flex: 1; font-size: 14.5px; color: var(--text); }
#settings .st-selbar .ak-btn { min-height: 38px; flex: none; font-size: 13px; }
#settings .st-row { display: grid; grid-template-columns: 22px 58px minmax(0, 1fr); gap: 9px; align-items: center;
  width: 100%; min-height: 60px; padding: 6px 0; border-bottom: 1px solid var(--line); text-align: left; }
#settings .st-row.sel { background: var(--accent-tint); border-radius: 10px; }
#settings .st-row.nopick { grid-template-columns: 58px minmax(0, 1fr); }
#settings .st-row .gm-res { width: 58px; font-size: 10px; }
#settings .st-tx { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
#settings .st-ti { font-size: 13.5px; color: var(--text); overflow-wrap: anywhere; }
#settings .st-mi { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
#settings .st-keep { display: inline-flex; align-items: center; gap: 4px; margin-left: 6px; font-size: 11px;
  color: var(--accent); white-space: nowrap; vertical-align: 1px; }
#settings .st-keep svg { width: 13px; height: 13px; fill: currentColor; }
#settings .st-cb { width: 22px; height: 22px; border-radius: 6px; border: 1.5px solid var(--muted);
  display: grid; place-items: center; }
#settings .st-row.sel .st-cb { border-color: var(--accent); background: var(--accent); color: var(--bg); }
#settings .st-cb .ak-ico { width: 16px; height: 16px; stroke-width: 2.4; }
#settings .st-foot { display: flex; align-items: center; gap: 10px; margin-top: 12px; }
#settings .st-foot .st-selt { font-size: 13px; }
#settings .st-foot .ak-btn { min-height: 44px; flex: none; font-size: 13px; }

#settings .st-scrim { position: absolute; inset: 0; z-index: 3;
  background: rgba(var(--shade-rgb), calc(0.6 * var(--shade-k))); }
#settings .st-sheet { position: absolute; left: 0; right: 0; bottom: 0; z-index: 4; max-width: 560px;
  margin: 0 auto; max-height: calc(100% - 10px); overflow-y: auto; background: var(--sheet);
  border-radius: 18px 18px 0 0; border-top: 1px solid var(--line-2);
  padding: 8px 18px calc(16px + env(safe-area-inset-bottom)); }
#settings .st-sheet .grab { width: 36px; height: 4px; border-radius: 2px; background: var(--faint);
  margin: 2px auto 9px; }
#settings .st-sheet h2 { font-size: 16px; font-weight: 500; margin: 0 0 3px; color: var(--text);
  line-height: 1.3; }
#settings .st-sheet .st-sub { margin: 0 0 8px; font-size: 12px; color: var(--muted); line-height: 1.4; }
#settings .st-note { margin: 0 0 6px; font-size: 13px; color: var(--muted); line-height: 1.4; }
#settings .st-note b { color: var(--text); font-weight: 500; }
#settings .st-acts { display: flex; gap: 10px; margin-top: 12px; }
#settings .st-acts .ak-btn { flex: 1; min-height: 46px; display: inline-flex; align-items: center;
  justify-content: center; gap: 8px; font-size: 14px; }
#settings .st-acts .ak-btn.confirm-del { color: var(--danger); border-color: rgba(var(--danger-rgb), 0.55);
  font-size: 13.5px; padding: 0 8px; }
#settings .st-cons { list-style: none; margin: 7px 0 8px; padding: 0; display: grid; gap: 7px; }
#settings .st-cons li { position: relative; padding-left: 18px; font-size: 12.5px; color: var(--text);
  line-height: 1.35; }
#settings .st-cons li::before { content: ""; position: absolute; left: 3px; top: 5px; width: 7px; height: 7px;
  border-radius: 50%; border: 1.5px solid var(--danger); }
#settings .st-cons span { display: block; color: var(--muted); font-size: 11.5px; }
#settings .st-prot { margin: 0; padding: 8px 10px; border-radius: 10px; background: var(--raise);
  border: 1px solid var(--line-2); font-size: 12px; color: var(--text); line-height: 1.4; }
#settings .st-cap { display: flex; flex-direction: column; margin: 0; }
#settings .st-cap .gx-row { min-height: 44px; padding: 4px 0; }
#settings .st-cap .gx-row:last-child { border-bottom: 0; }
#settings .st-cap-val { width: 70px; min-height: 32px; border-radius: 8px; display: inline-grid; place-items: center;
  border: 1px solid var(--line-2); background: rgba(var(--well-rgb), calc(0.5 * var(--well-k)));
  color: var(--muted); font-size: 13px; margin-left: auto; }
#settings .st-cap-note { margin: 7px 0 0; font-size: 12px; color: var(--muted); line-height: 1.45; }
#settings .st-sheet .ak-btn.wide { width: 100%; min-height: 46px; margin-top: 12px; display: flex;
  align-items: center; justify-content: center; }
#settings .st-prev { margin: 9px 0 0; padding: 9px 11px; border-radius: 10px;
  border: 1px solid rgba(var(--danger-rgb), 0.35); background: rgba(var(--danger-rgb), 0.06); }
#settings .st-prevh { font-size: 13px; color: var(--text); font-weight: 500; }
#settings .st-prev p { margin: 3px 0 0; font-size: 12px; color: var(--text); line-height: 1.4; }
#settings .st-prev .st-small { color: var(--muted); font-size: 11.5px; }
#settings .st-mini { display: grid; gap: 1px; margin-top: 5px; }
#settings .st-mini span { font-size: 11.5px; color: var(--muted); }

#settings .st-lrow { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 9px; align-items: center;
  min-height: 50px; padding: 6px 0; border-bottom: 1px solid var(--line); width: 100%; text-align: left; }
#settings .st-lrow.ord { grid-template-columns: 54px minmax(0, 1fr) auto; }
#settings .st-lrow .st-ord { font-size: 10.5px; letter-spacing: 0.06em; color: var(--muted); text-align: center;
  padding: 3px 0; border: 1px solid var(--line-2); border-radius: 6px; }
#settings .st-lrow .st-rt2 { font-size: 12px; color: var(--muted); text-align: right; }
#settings .st-lrow .st-drop { color: var(--danger); border-color: rgba(var(--danger-rgb), 0.45); }
#settings .st-lrow.dis, #settings .st-lrow.miss .st-ti { color: var(--danger); }
#settings .st-lrow .st-mi2 { display: block; font-size: 11.5px; color: var(--muted); line-height: 1.35; }
#settings .st-dz { color: var(--danger); border-color: rgba(var(--danger-rgb), 0.5); }
#settings .st-orphan { margin-top: 14px; padding: 11px 13px; border-radius: 12px; border: 1px solid var(--line-2);
  background: var(--raise); }
#settings .st-orphan .st-rt { font-size: 13.5px; }
#settings .st-orphan .st-rp { margin-left: 0; margin-top: 3px; }
#settings .st-orphan .st-racts { margin-left: 0; }
#settings .st-jsum { margin: 6px 0 0; padding: 10px 12px; border-radius: 12px; border: 1px solid var(--line-2);
  background: var(--raise); }
#settings .st-jsum .jt { font-size: 14px; color: var(--text); }
#settings .st-jsum .jm { margin-top: 2px; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
#settings .st-sheet .st-h2s { margin: 10px 0 3px; font-size: 12px; font-weight: 500; color: var(--muted);
  font-variant-caps: all-small-caps; letter-spacing: 0.12em; }
"""


def head(s, title, back=True):
    b = ('<button class="iconbtn" aria-label="' + s["back_aria"] + '">' + BACK + "</button>") if back else ""
    return '<header class="shead">' + b + "<h1>" + title + "</h1></header>"


def kind(name, size, count, why, notes=(), state="", disabled=False):
    aria = name + ", " + size + ", " + count + ". " + why
    if state:
        aria += " " + state
    for n in notes:
        aria += " " + n + "."
    cls = "stkind" + (" hasnotes" if notes or state else "")
    dis = ' aria-disabled="true"' if disabled else ""
    sub = '<span class="ct">' + count + "</span>"
    state_s = ('<span class="busyflag">' + state + "</span>") if state else ""
    note_s = "".join('<span class="kep">' + n + "</span>" for n in notes)
    return ('<button class="' + cls + '"' + dis + ' aria-label="' + aria + '">'
            '<span class="nm">' + name + '</span><span class="sz">' + size + '</span>'
            '<span class="go">' + CHEV + '</span>' + sub + state_s + note_s + "</button>")


def kind_rows(s, busy=False):
    art = kind(s["art"], s["art_sz"], s["art_n"], s["art_why"],
               state=(s["busy"] + " · " + s["busy_art"]) if busy else "", disabled=busy)
    models = kind(s["models"], s["models_sz"], s["models_n"], s["models_why"],
                  state=s["busy_models"] if busy else "", disabled=busy)
    return (kind(s["games"], s["games_sz"], s["games_n"], s["games_why"]) +
            kind(s["logs"], s["logs_sz"], s["logs_n"], s["logs_why"],
                 notes=(s["logs_note"], s["logs_full"])) +
            art + models +
            kind(s["analysis"], s["analysis_sz"], s["analysis_n"], s["analysis_why"]) +
            kind(s["trash"], s["trash_sz"], s["trash_n"], s["trash_why"]))


def total_card(s):
    return ('<section><h2>' + s["used"] + '</h2>'
            '<div class="st-total"><div class="st-used">' + s["total"] + '</div>'
            '<div class="st-usedl">' + s["total_sub"] + "</div></div></section>")


def limit_block(s, paused=False):
    val = s["paused"] if paused else s["cap_v"]
    return ('<section><h2>' + s["limit"] + '</h2><div class="st-limit">'
            '<button class="pickbtn" aria-haspopup="dialog"><span class="nm">' + val + "</span>" +
            CHEV + "</button></div></section>")


def overview_body(s, state="over"):
    notice = ""
    if state == "over":
        notice = notice_card(s, s["over_t"], s["over_b"], [("ak-btn", s["review_limit"])], warn=True)
    elif state == "busy":
        notice = notice_card(s, s["busy_t"], s["busy_b"], [])
    elif state == "restored":
        notice = notice_card(s, s["restored"], s["restored_b"], [("ak-btn pri", s["restored_btn"])])
    elif state == "interrupted":
        notice = notice_card(s, s["int_t"], s["int_b"], [("ak-btn pri", s["int_btn"])], warn=True)
    rebuild = ('<button class="st-action"><span class="at">' + s["rebuild"] + '</span>'
               '<span class="ah">' + s["rebuild_hint"] + "</span>" + CHEV + "</button>")
    return ('<div class="sbody st-body">' + notice + total_card(s) +
            '<section><h2>' + s["bykind"] + '</h2><div class="stlist">' + kind_rows(s, state == "busy") +
            "</div></section>" +
            ('<section>' + rebuild + "</section>" if state == "over" else "") +
            limit_block(s, paused=(state == "restored")) + "</div>")


def notice_card(s, title, body, actions, warn=False):
    acts = ""
    if actions:
        acts = '<div class="st-racts">' + "".join(
            '<button class="' + cls + '">' + label + "</button>" for cls, label in actions) + "</div>"
    body_s = ('<p class="st-rp">' + body + "</p>") if body else ""
    return ('<div class="st-notice' + (" warn" if warn else "") + '" role="note"><div class="st-rh">' + INFO +
            '<span class="st-rt">' + title + "</span></div>" + body_s + acts + "</div>")


def game_row(row, select_mode):
    badge, style, decks, meta, kept, on, hosted = row
    star = ('<span class="st-keep">' + STAR + S_LABEL["kept"] + "</span>") if kept else ""
    cb = ('<span class="st-cb" aria-hidden="true">' + (TICK if on else "") + "</span>") if select_mode else ""
    cls = "st-row" + (" sel" if select_mode and on else "") + ("" if select_mode else " nopick")
    label = badge + ", " + decks + ", " + meta + (", " + S_LABEL["kept"] if kept else "")
    pressed = (' aria-pressed="' + ("true" if on else "false") + '"') if select_mode else ""
    return ('<button class="' + cls + '"' + pressed + ' aria-label="' + label + '">' + cb +
            '<span class="gm-res gm-' + style + '" aria-hidden="true">' + badge +
            '</span><span class="st-tx"><span class="st-ti">' + decks + star + "</span>"
            '<span class="st-mi">' + meta + "</span></span></button>")


S_LABEL = {}


def games_toolbar(s):
    return ('<div class="st-tools"><div class="gm-chips" role="group" aria-label="' + s["filter_all"] + '">'
            '<button class="sel" aria-pressed="true">' + s["filter_all"] + "</button>"
            '<button aria-pressed="false">' + s["filter_hosted"] + "</button>"
            '<button aria-pressed="false">' + s["filter_bot"] + "</button>"
            '<button aria-pressed="false">' + s["filter_people"] + "</button></div>"
            '<button class="ak-btn st-select" aria-pressed="true">' + s["select"] + "</button></div>"
            '<p class="st-presshint">' + s["select_hint"] + "</p>")


def games_body(s, lang, select_mode=True):
    rows = "".join(game_row(r, select_mode) for r in GAMES[lang])
    foot = ('<div class="st-foot"><span class="st-selt">' + s["sel"] + " · " + s["sel_size"] + "</span>"
            '<button class="ak-btn pri">' + s["review_del"] + "</button></div>") if select_mode else ""
    bar = ('<div class="st-selbar"><span class="st-selt" role="status">' + s["sel"] + "</span>"
           '<button class="ak-btn">' + s["all"] + "</button></div>") if select_mode else ""
    return ('<div class="sbody st-body">' + games_toolbar(s) + bar +
            '<div class="stlist">' + rows + "</div>" + foot + "</div>")


def cons_lines(s, n):
    """Consequence lines for a preview of n games: the plan's singular strings for one game, plural above it."""
    k = "" if n == 1 else "_pl"
    return s["c_slim" + k], s["c_full" + k], s["c_last" + k]


def confirm_sheet(s, n=23):
    slim, full, last = cons_lines(s, n)
    return ('<div class="st-scrim"></div><div class="st-sheet" role="alertdialog" aria-modal="true" '
            'aria-labelledby="st-confirm-t" aria-describedby="st-confirm-n">'
            '<div class="grab"></div><h2 id="st-confirm-t">' + s["confirm_t"] + "</h2>"
            '<p class="st-sub">' + s["confirm_sub"] + "</p>"
            '<ul class="st-cons">'
            "<li>" + slim + "<span>" + s["c_slim_n"] + "</span></li>"
            "<li>" + full + "<span>" + s["c_full_n"] + "</span></li>"
            "<li>" + last + "<span>" + s["c_last_n"] + "</span></li></ul>"
            '<p class="st-prot">' + s["c_prot"] + "</p>"
            '<p class="st-note" id="st-confirm-n" style="margin-top:8px"><b>' + s["c_warn"] + "</b></p>"
            '<div class="st-acts"><button class="ak-btn">' + s["cancel"] + "</button>"
            '<button class="ak-btn confirm-del">' + s["delete"] + "</button></div></div>")


def cap_row(label, on=False, extra=""):
    return ('<button class="gx-row" role="radio" aria-checked="' + ("true" if on else "false") + '">'
            '<span class="gx-radio' + (" on" if on else "") + '" aria-hidden="true"></span>'
            "<span>" + label + "</span>" + extra + "</button>")


def cap_sheet(s):
    custom = '<span class="st-cap-val">' + s["cap_ph"] + "</span>"
    rows = (cap_row(s["cap_off"]) + cap_row(s["cap_300"], True) + cap_row(s["cap_500"]) +
            cap_row(s["cap_1"]) + cap_row(s["cap_custom"], extra=custom))
    return ('<div class="st-scrim"></div><div class="st-sheet" role="dialog" aria-modal="true" '
            'aria-labelledby="st-cap-t"><div class="grab"></div><h2 id="st-cap-t">' + s["cap_title"] + "</h2>"
            '<p class="st-sub">' + s["cap_sub"] + "</p>"
            '<div class="st-cap" role="radiogroup" aria-label="' + s["cap_title"] + '">' + rows + "</div>"
            '<p class="st-cap-note">' + s["cap_note"] + "</p>"
            '<div class="st-prev"><div class="st-prevh">' + s["cap_prev_t"] + "</div>"
            "<p>" + s["cap_prev_b"] + "</p>"
            '<div class="st-mini"><span>Blue-Eyes vs Branded · 2 Dec · 0.4 MB</span>'
            "<span>Labrynth vs Tenpai · 1 Dec · 0.4 MB</span></div>"
            '<p class="st-small">' + s["cap_prev_keep"] + "</p>"
            '<p class="st-small">' + s["cap_prev_full"] + "</p></div>"
            '<button class="ak-btn pri wide">' + s["cap_apply"] + "</button></div>")


def report_body(s, lang):
    card = ('<div class="st-notice" role="note"><div class="st-rh">' + INFO +
            '<span class="st-rt">' + s["rep_t"] + "</span></div>"
            '<p class="st-rp">' + s["rep_b"] + "</p>"
            '<div class="st-rlines"><span>' + s["rep_1"] + "</span><span>" + s["rep_2"] +
            "</span><span>" + s["rep_3"] + "</span>"
            '<span class="sk">' + s["rep_skip_t"] + " · " + s["rep_skip_b"] + "</span></div>"
            '<div class="st-racts"><button class="ak-btn pri">' + s["rep_show"] + "</button>"
            '<button class="ak-btn">' + s["rep_change"] + "</button></div></div>")
    chips = ('<div class="gm-chips" role="group" aria-label="' + s["filter_all"] + '">'
             '<button class="sel" aria-pressed="true">' + s["filter_all"] + "</button>"
             '<button aria-pressed="false">' + s["filter_hosted"] + "</button>"
             '<button aria-pressed="false">' + s["filter_bot"] + "</button>"
             '<button aria-pressed="false">' + s["filter_people"] + "</button></div>")
    rows = "".join(game_row(r, False) for r in GAMES[lang][:7])
    return '<div class="sbody st-body">' + card + chips + '<div class="stlist">' + rows + "</div></div>"


def datarow(title, meta="", right="", miss=False):
    return ('<div class="st-lrow' + (" miss" if miss else "") + '">'
            '<span class="st-tx"><span class="st-ti">' + title + "</span>" +
            ('<span class="st-mi2">' + meta + "</span>" if meta else "") + "</span>" +
            ('<span class="st-rt2">' + right + "</span>" if right else "") + "</div>")


def recovered_body(s, lang):
    rows = "".join(datarow(name, meta + " · " + rec) for name, meta, rec in RECOVERED[lang])
    more = "".join(game_row(r, False) for r in GAMES[lang][2:8])
    return ('<div class="sbody st-body">' + notice_card(s, s["rec_t"], s["rec_b"],
            [("ak-btn pri", s["rec_btn"])]) +
            '<section><h2>' + s["rec_sec"] + '</h2><div class="stlist">' + rows + "</div></section>"
            '<section><h2>' + s["games_title"] + '</h2><div class="stlist">' + more + "</div></section></div>")


def lan_sheet(s):
    rows = ""
    for name, on in LAN["en"]:
        cb = '<span class="st-cb" aria-hidden="true">' + (TICK if on else "") + "</span>"
        rows += ('<button class="st-row' + (" sel" if on else "") + '" aria-pressed="' +
                 ("true" if on else "false") + '" aria-label="' + name + ", " + s["lan_meta"] + '">' + cb +
                 '<span class="gm-res gm-s" aria-hidden="true">LAN</span>'
                 '<span class="st-tx"><span class="st-ti">' + name + '</span>'
                 '<span class="st-mi">' + s["lan_meta"] + "</span></span></button>")
    return ('<div class="st-scrim"></div><div class="st-sheet" role="dialog" aria-modal="true" '
            'aria-labelledby="st-lan-t"><div class="grab"></div><h2 id="st-lan-t">' + s["lan_t"] + "</h2>"
            '<p class="st-sub">' + s["lan_b"] + "</p>"
            '<div class="st-selbar"><span class="st-selt" role="status">' + s["lan_sel"] + "</span></div>"
            '<div class="stlist">' + rows + "</div>"
            '<div class="st-acts"><button class="ak-btn pri">' + s["lan_restore"] + "</button>"
            '<button class="ak-btn st-dz">' + s["lan_delete"] + "</button></div>"
            '<p class="st-cap-note">' + s["lan_over"] + "</p></div>")


def trash_sheet(s, lang):
    rows = "".join(datarow(name, meta.split("·")[0].strip(), meta.split("·")[-1].strip())
                   for name, meta in TRASH[lang])
    kept = datarow("Mathmech vs Spright", s["trash_keep_why"], "0.4 MB", miss=True)
    return ('<div class="st-scrim"></div><div class="st-sheet" role="dialog" aria-modal="true" '
            'aria-labelledby="st-trash-t"><div class="grab"></div><h2 id="st-trash-t">' + s["trash_t"] +
            "</h2><p class=\"st-sub\">" + s["trash_b"] + "</p>"
            '<h2 class="st-h2s">' + s["trash_elig"] + '</h2><div class="stlist">' + rows + "</div>"
            '<h2 class="st-h2s">' + s["trash_kept"] + '</h2><div class="stlist">' + kept + "</div>"
            '<p class="st-cap-note">' + s["trash_log_note"] + "</p>"
            '<button class="ak-btn st-dz wide">' + s["trash_btn"] + "</button></div>")


def rebuild_sheet(s, lang):
    rows = "".join(datarow(name, meta.split("·")[0].strip(), meta.split("·")[-1].strip())
                   for name, meta in REBUILD[lang])
    return ('<div class="st-scrim"></div><div class="st-sheet" role="dialog" aria-modal="true" '
            'aria-labelledby="st-rb-t"><div class="grab"></div><h2 id="st-rb-t">' + s["rb_t"] + "</h2>"
            '<p class="st-sub">' + s["rb_b"] + "</p>"
            '<div class="stlist">' + rows + "</div>"
            '<p class="st-cap-note">' + s["rb_note"] + "</p>"
            '<div class="st-acts"><button class="ak-btn">' + s["rb_cancel"] + "</button>"
            '<button class="ak-btn pri">' + s["rb_btn"] + "</button></div></div>")


def expired_sheet(s):
    return ('<div class="st-scrim"></div><div class="st-sheet" role="alertdialog" aria-modal="true" '
            'aria-labelledby="st-exp-t"><div class="grab"></div><h2 id="st-exp-t">' + s["exp_t"] + "</h2>"
            '<p class="st-sub">' + s["exp_b"] + "</p>"
            '<div class="st-acts"><button class="ak-btn">' + s["exp_close"] + "</button>"
            '<button class="ak-btn pri">' + s["exp_again"] + "</button></div></div>")


def journal_body(s, lang):
    jrows = [("1", "Blue-Eyes vs Branded", "0.4 MB", False),
             ("2", s["j_missing"], "", True),
             ("3", "Labrynth vs Tenpai", "0.4 MB", False)]
    rows = ""
    for n, name, size, missing in jrows:
        right = '<span class="st-rt2">' + size + "</span>" if size else ""
        rows += ('<div class="st-lrow ord' + (" miss" if missing else "") + '">'
                 '<span class="st-ord">' + s["j_duel"] + " " + n + '</span>'
                 '<span class="st-tx"><span class="st-ti">' + name + "</span></span>" + right + "</div>")
    facts = "".join(datarow(k, "", v) for k, v in (
        (s["j_format"], s["j_format_v"]), (s["j_started"], s["j_started_v"]),
        (s["j_ended"], s["j_ended_v"]), (s["j_duels"], s["j_duels_v"]),
        (s["j_log"], s["j_log_v"])))
    return ('<div class="sbody st-body">'
            '<div class="st-jsum"><div class="jt">' + s["j_session"] + '</div>'
            '<div class="jm">' + s["j_meta"] + "</div></div>"
            '<section><h2>' + s["j_linked"] + '</h2><div class="stlist">' + rows + "</div></section>"
            '<section><h2>' + s["j_facts"] + '</h2><div class="stlist">' + facts + "</div></section>"
            '<div class="st-orphan"><div class="st-rh">' + INFO + '<span class="st-rt">' + s["j_orphan"] +
            '</span></div><p class="st-rp">' + s["j_orphan_b"] + "</p>"
            '<div class="st-racts"><button class="ak-btn">' + s["j_remove"] + "</button></div></div></div>")


def page(s, body, lang, sheet=""):
    return ('<!doctype html><html lang="' + lang + '" style="background:#141310"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
            '<meta name="theme-color" content="#141310"><meta name="color-scheme" content="dark">'
            '<link rel="stylesheet" href="styles.css"><link rel="stylesheet" href="features/ask/ask.css">'
            '<link rel="stylesheet" href="features/games/games.css">'
            '<style>' + CSS + "</style></head><body>"
            '<div id="settings" role="dialog" aria-modal="true">' + body + sheet + "</div></body></html>")


def screen_html(s, lang, name):
    S_LABEL.update(s)
    if name == "storage":
        return page(s, head(s, s["title"]) + overview_body(s, "over"), lang)
    if name == "storage-busy":
        return page(s, head(s, s["title"]) + overview_body(s, "busy"), lang)
    if name == "storage-restored":
        return page(s, head(s, s["title"]) + overview_body(s, "restored"), lang)
    if name == "storage-interrupted":
        return page(s, head(s, s["title"]) + overview_body(s, "interrupted"), lang)
    if name == "storage-games":
        return page(s, head(s, s["games_title"]) + games_body(s, lang), lang)
    if name == "storage-confirm":
        return page(s, head(s, s["games_title"]) + games_body(s, lang), lang, confirm_sheet(s))
    if name == "storage-cap":
        return page(s, head(s, s["title"]) + overview_body(s, "over"), lang, cap_sheet(s))
    if name == "storage-report":
        return page(s, head(s, s["report_t"]) + report_body(s, lang), lang)
    if name == "storage-recovered":
        return page(s, head(s, s["title"]) + recovered_body(s, lang), lang)
    if name == "storage-lan-found":
        return page(s, head(s, s["games_title"]) + games_body(s, lang, select_mode=False), lang, lan_sheet(s))
    if name == "storage-trash":
        return page(s, head(s, s["title"]) + overview_body(s, "over"), lang, trash_sheet(s, lang))
    if name == "storage-rebuild":
        return page(s, head(s, s["rb_title"]) + overview_body(s, "over"), lang, rebuild_sheet(s, lang))
    if name == "storage-expired":
        return page(s, head(s, s["games_title"]) + games_body(s, lang), lang, expired_sheet(s))
    if name == "storage-journal":
        return page(s, head(s, s["j_title"]) + journal_body(s, lang), lang)
    raise SystemExit("unknown screen " + name)


# Text contrast and layout check, run in the page after rendering: every element with its own text, its
# effective colour over the composited ancestor backgrounds, opacity included. It also reports text that
# leaves the viewport or overflows its own box.
CHECK = """() => {
  const parse = (s) => {
    const m = s.match(/rgba?\\(([^)]+)\\)/);
    if (!m) return [0, 0, 0, 1];
    const p = m[1].split(/[ ,\\/]+/).filter(Boolean).map(Number);
    return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1];
  };
  const over = (fg, bg) => {
    const a = fg[3] + bg[3] * (1 - fg[3]);
    if (a === 0) return [0, 0, 0, 0];
    return [(fg[0]*fg[3] + bg[0]*bg[3]*(1-fg[3]))/a, (fg[1]*fg[3] + bg[1]*bg[3]*(1-fg[3]))/a,
            (fg[2]*fg[3] + bg[2]*bg[3]*(1-fg[3]))/a, a];
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]);
  };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const bgOf = (el) => {
    const chain = [];
    for (let n = el; n; n = n.parentElement) chain.push(n);
    let bg = [0, 0, 0, 1];
    for (const n of chain.reverse()) bg = over(parse(getComputedStyle(n).backgroundColor), bg);
    return bg;
  };
  const W = document.documentElement.clientWidth;
  const out = [], overflows = [];
  document.querySelectorAll('body *').forEach((el) => {
    if (el.closest('[aria-hidden="true"], script, style, option')) return;
    let own = '';
    for (const n of el.childNodes) if (n.nodeType === 3) own += n.textContent;
    own = own.replace(/\\s+/g, ' ').trim();
    if (!own) return;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') return;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    let k = 1;
    for (let n = el; n; n = n.parentElement) k *= Number(getComputedStyle(n).opacity || 1);
    const fg0 = parse(cs.color); fg0[3] *= k;
    const bg = bgOf(el);
    const fg = over(fg0, bg);
    out.push({text: own.slice(0, 42), fg: cs.color, bg: 'rgb(' + bg.slice(0, 3).map(Math.round).join(',') + ')',
              ratio: Math.round(ratio(fg, bg) * 100) / 100, size: cs.fontSize,
              cls: (el.className && String(el.className).split(' ')[0]) || el.tagName.toLowerCase()});
    if (r.right > W + 0.5 || r.left < -0.5) overflows.push(own.slice(0, 30) + ' (' + Math.round(r.left) + '..' + Math.round(r.right) + ' at ' + W + ')');
    if (el.scrollWidth > el.clientWidth + 1 && cs.overflow !== 'visible')
      overflows.push(own.slice(0, 30) + ' clipped in ' + el.className);
  });
  return {items: out, overflows};
}"""

SHOTS = ["storage", "storage-games", "storage-confirm", "storage-cap", "storage-report",
         "storage-busy", "storage-restored", "storage-recovered", "storage-interrupted",
         "storage-lan-found", "storage-trash", "storage-rebuild", "storage-expired", "storage-journal"]

MOCK = {"html": ""}


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(web), **kw)

    def do_GET(self):
        if self.path.split("?")[0] == "/__mock.html":
            body = MOCK["html"].encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

all_ratios, problems = [], []
with sync_playwright() as p:
    b = launch(p)
    for lang, s in S.items():
        for name in SHOTS:
            ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True,
                                has_touch=True, color_scheme="dark")
            pg = ctx.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto("about:blank")
            MOCK["html"] = screen_html(s, lang, name)
            pg.goto(f"http://127.0.0.1:{PORT}/__mock.html")
            pg.wait_for_load_state("networkidle")
            pg.evaluate("() => document.fonts.ready")
            pg.wait_for_timeout(150)
            res = pg.evaluate(CHECK)
            for item in res["items"]:
                all_ratios.append((name, lang, item))
                if item["ratio"] < 4.5:
                    problems.append(f'{name}-{lang}: {item["ratio"]}:1  {item["text"]!r} ({item["cls"]})')
            problems.extend(f"{name}-{lang}: overflow {o}" for o in res["overflows"])
            if errs:
                problems.append(f"{name}-{lang}: page errors: {'; '.join(errs)}")
            f = out / f"{name}-{lang}.png"
            pg.screenshot(path=str(f))
            ctx.close()
            # The same page at 360 px: no clipped text on smaller phones.
            ctx = b.new_context(viewport={"width": 360, "height": 800}, device_scale_factor=1, is_mobile=True,
                                has_touch=True, color_scheme="dark")
            pg = ctx.new_page()
            pg.goto(f"http://127.0.0.1:{PORT}/__mock.html")
            pg.wait_for_load_state("networkidle")
            pg.evaluate("() => document.fonts.ready")
            pg.wait_for_timeout(80)
            small = pg.evaluate(CHECK)
            problems.extend(f"{name}-{lang} @360: overflow {o}" for o in small["overflows"])
            problems.extend(f'{name}-{lang} @360: {i["ratio"]}:1  {i["text"]!r}' for i in small["items"]
                            if i["ratio"] < 4.5)
            ctx.close()
    b.close()
srv.shutdown()

# One line per (screen, foreground, background) pair, plus the worst ratio per screen.
seen, lines = set(), []
for name, lang, item in all_ratios:
    key = (name, lang, item["fg"], item["bg"])
    if key in seen:
        continue
    seen.add(key)
    lines.append(f'{name:<22} {lang:<5} {item["ratio"]:>5.2f}:1  {item["fg"]:<18} on {item["bg"]:<15}  '
                 f'{item["cls"]:<12} {item["text"]!r}')
print("text contrast (WCAG AA needs >= 4.5:1):")
print("\n".join(lines))
for name in SHOTS:
    for lang in S:
        vals = [i["ratio"] for n, l, i in all_ratios if n == name and l == lang]
        print(f"min {name}-{lang}: {min(vals):.2f}:1 over {len(vals)} text elements")
files = sorted(out.glob("*.png"))
if problems:
    print("\nPROBLEMS:")
    print("\n".join(problems))
    raise SystemExit(1)
print(f"\n{len(files)} mocks")
print("\n".join(f"{f.name}  {f.stat().st_size} B" for f in files))
