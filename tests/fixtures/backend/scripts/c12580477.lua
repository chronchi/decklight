-- Test-only script for ADR 0013 stage 1a fixtures. Duel.ShuffleSetCard over one face-down Xyz with a
-- material and one plain face-down monster goes through libduel.cpp duel_shuffle_setcard, whose second
-- list carries the overlay host for the Xyz and a zero sentinel for the plain card.
function c12580477.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c12580477.op)
	c:RegisterEffect(e)
end
function c12580477.op(e,tp,eg,ep,ev,re,r,rp)
	local xyz=Debug.AddCard(84013237,tp,tp,LOCATION_MZONE,0,POS_FACEDOWN_DEFENSE,true)
	Debug.AddCard(89631139,tp,tp,LOCATION_MZONE,0,POS_FACEDOWN_DEFENSE,true)
	local other=Debug.AddCard(89631139,tp,tp,LOCATION_MZONE,1,POS_FACEDOWN_DEFENSE,true)
	local g=Group.CreateGroup()
	g:AddCard(xyz)
	g:AddCard(other)
	Duel.ShuffleSetCard(g)
end
