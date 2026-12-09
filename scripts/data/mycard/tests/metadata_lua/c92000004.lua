-- ADR 0013 metadata witness: write a DECK_TOP, then clear/recreate the field in the same processor
-- step. duel::clear() preserves message_buffer, so the pending metadata rows must survive too.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	local n=Duel.GetFieldGroupCount(tp,LOCATION_DECK,0)
	local c=Duel.GetFieldCard(tp,LOCATION_DECK,n-1)
	if c then c:ReverseInDeck() end
	Debug.ReloadFieldBegin(0)
end
