-- ADR 0013 1a.0 positive case: SELECT_UNSELECT_CARD with both lists from the hidden deck.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	local g=Duel.GetMatchingGroup(aux.FilterBoolFunction(Card.IsCode,91000002),tp,LOCATION_DECK,0,nil)
	local u=Duel.GetMatchingGroup(aux.FilterBoolFunction(Card.IsCode,91000003),tp,LOCATION_DECK,0,nil)
	if #g>0 and #u>0 then g:SelectUnselect(u,tp,true,false,0,1) end
end
