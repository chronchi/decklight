-- Test-only script for ADR 0013 stage 1a fixtures. Duel.SSet of two hand traps goes through
-- operations.cpp sset_g, whose MSG_SHUFFLE_SET_CARD second list is all zero sentinels.
function c81439173.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c81439173.op)
	c:RegisterEffect(e)
end
function c81439173.op(e,tp,eg,ep,ev,re,r,rp)
	Debug.AddCard(44095762,tp,tp,LOCATION_HAND,0,POS_FACEDOWN_DEFENSE,true)
	Debug.AddCard(44095762,tp,tp,LOCATION_HAND,0,POS_FACEDOWN_DEFENSE,true)
	local g=Duel.GetMatchingGroup(nil,tp,LOCATION_HAND,0,nil)
	Duel.SSet(tp,g)
end
