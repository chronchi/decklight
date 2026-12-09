-- Test-only script for ADR 0013 stage 1a, select-independent subphase.
-- The MyCard core's own writers produce MSG_SELECT_YESNO, MSG_SELECT_OPTION, MSG_SORT_CARD,
-- MSG_ANNOUNCE_RACE, MSG_ANNOUNCE_CARD and MSG_ANNOUNCE_NUMBER, in that order, from these six
-- real Lua entry points (playerop.cpp writers cited in the manifest). The driver answers each
-- pending select with an index/code; the fixture expected bytes are hand-derived from the writer
-- source, not from this script's captured output.
function c5318639.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c5318639.op)
	c:RegisterEffect(e)
end
function c5318639.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.SelectYesNo(tp,0x12345678)
	Duel.SelectOption(tp,100,200,300)
	Duel.SortDecktop(tp,tp,2)
	Duel.AnnounceRace(tp,1,1)
	Duel.AnnounceCard(tp,89631139)
	Duel.AnnounceNumber(tp,7,8,9)
end
