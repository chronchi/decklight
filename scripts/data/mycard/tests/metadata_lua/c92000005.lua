-- ADR 0013 metadata witness: 4097 DECK_TOP frames in one undrained buffer. The 4097th row sets
-- the sticky overflow flag instead of growing or clearing the stream.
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
	for i=1,4097 do
		if c then c:ReverseInDeck() end
	end
end
