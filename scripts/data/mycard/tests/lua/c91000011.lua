-- ADR 0013 1a.0 positive case: SELECT_CARD over duplicate deck codes with hidden true sequences.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.SelectMatchingCard(tp,aux.FilterBoolFunction(Card.IsCode,91000002),tp,LOCATION_DECK,0,1,99,nil)
end
