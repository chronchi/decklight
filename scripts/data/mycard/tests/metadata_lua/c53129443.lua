-- ADR 0013 metadata witness: Card.ReverseInDeck on the top card sets POS_FACEUP_DEFENSE (0x4) and
-- writes a DECK_TOP with the native high bit. The metadata row must carry 0x4.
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
end
