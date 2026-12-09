-- ADR 0013 1a.0 positive case: SELECT_CARD followed by SELECT_CHAIN while the card list is stale.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	local g=Duel.SelectMatchingCard(tp,aux.FilterBoolFunction(Card.IsCode,91000007),tp,LOCATION_DECK,0,2,2,nil)
	if g then Duel.SendtoGrave(g,REASON_EFFECT) end
end
